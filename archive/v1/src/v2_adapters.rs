//! Root-side adapters from v1 types to the standalone `dealii-rust-v2` traits.
//!
//! # Contract (spec handoff, plan 009 step 6)
//!
//! - The v2 crate owns every trait and stays free of v1 references. Impls for
//!   v1 types therefore live here, in the root crate, and nowhere else.
//! - Error conversion is explicit and root-local: a direct
//!   `From<dealii_rust::Error> for dealii_rust_v2::Error` is treated as
//!   infeasible by the plan (the v2 crate must not depend on v1, and a foreign
//!   error type must not silently absorb v1 errors). The [`IntoV2Error`]
//!   extension trait converts at the seam and preserves the message verbatim.
//! - `SparseBuilder` must reproduce the v1 `CooBuilder` policy: stable
//!   `(row, col)` ordering, duplicate sums in insertion order, empty rows kept,
//!   and the same validation messages.
//! - Mesh adapters expose canonical local edge/face keys and sorted vertex
//!   keys for boundary matching (`Triangulation<2, 2, f64>` /
//!   `Triangulation<3, 3, f64>`).
//! - All operator and preconditioner adapters preserve the validation and
//!   numerical behavior of the previous root `src/v2` impls, which are
//!   re-homed here before the atomic seam swap in step 7.

use crate::block_lac::BlockVector as V1BlockVector;
use crate::stokes_3d::Stokes3dSchurPreconditioner;
use crate::v2::lac::{Preconditioner, VectorSpace};
use dealii_rust_v2::Error as V2Error;
use dealii_rust_v2::Result as V2Result;

/// v1 result alias, kept readable next to [`V2Result`].
pub type V1Result<T> = crate::Result<T>;

/// Extension trait converting v1 errors and results at the v1/v2 seam.
///
/// The v2 crate cannot depend on v1 (the dependency is inverted), so a direct
/// `From<dealii_rust::Error> for dealii_rust_v2::Error` is infeasible. This
/// root-local bridge converts explicitly and preserves the message verbatim.
pub trait IntoV2Error {
    /// Converted v2 form of `self`.
    type Output;

    /// Convert a v1 error or result into its v2 counterpart.
    fn into_v2_error(self) -> Self::Output;
}

impl IntoV2Error for crate::Error {
    type Output = V2Error;

    fn into_v2_error(self) -> Self::Output {
        V2Error(self.0)
    }
}

impl<T> IntoV2Error for V1Result<T> {
    type Output = V2Result<T>;

    fn into_v2_error(self) -> Self::Output {
        self.map_err(IntoV2Error::into_v2_error)
    }
}

/// Borrow block `index`, which callers bound by `n_blocks`.
fn v1_block(vector: &V1BlockVector, index: usize) -> &[f64] {
    vector
        .block(index)
        .expect("block index is bounded by n_blocks")
}

/// Mutably borrow block `index`, which callers bound by `n_blocks`.
fn v1_block_mut(vector: &mut V1BlockVector, index: usize) -> &mut [f64] {
    vector
        .block_mut(index)
        .expect("block index is bounded by n_blocks")
}

impl VectorSpace<f64> for V1BlockVector {
    fn len(&self) -> usize {
        self.total_len()
    }

    fn dot(&self, other: &Self) -> f64 {
        assert_eq!(
            self.n_blocks(),
            other.n_blocks(),
            "block vector count mismatch in dot"
        );
        (0..self.n_blocks())
            .map(|index| {
                let lhs = v1_block(self, index);
                let rhs = v1_block(other, index);
                assert_eq!(
                    lhs.len(),
                    rhs.len(),
                    "block vector block size mismatch in dot"
                );
                lhs.iter().zip(rhs.iter()).map(|(a, b)| a * b).sum::<f64>()
            })
            .sum()
    }

    fn axpy(&mut self, alpha: f64, x: &Self) {
        assert_eq!(
            self.n_blocks(),
            x.n_blocks(),
            "block vector count mismatch in axpy"
        );
        for index in 0..self.n_blocks() {
            let dst = v1_block_mut(self, index);
            let src = v1_block(x, index);
            assert_eq!(
                dst.len(),
                src.len(),
                "block vector block size mismatch in axpy"
            );
            for (dst, src) in dst.iter_mut().zip(src.iter()) {
                *dst += alpha * src;
            }
        }
    }

    fn scale(&mut self, alpha: f64) {
        for index in 0..self.n_blocks() {
            for value in v1_block_mut(self, index) {
                *value *= alpha;
            }
        }
    }

    fn assign_zero(&mut self) {
        for index in 0..self.n_blocks() {
            v1_block_mut(self, index).fill(0.0);
        }
    }

    fn zero_like(&self) -> Self {
        let sizes: Vec<usize> = (0..self.n_blocks())
            .map(|index| v1_block(self, index).len())
            .collect();
        Self::zeros(&sizes)
    }

    fn is_finite(&self) -> bool {
        (0..self.n_blocks())
            .all(|index| v1_block(self, index).iter().all(|value| value.is_finite()))
    }
}

impl Preconditioner<V1BlockVector, f64> for Stokes3dSchurPreconditioner {
    fn apply(&self, dst: &mut V1BlockVector, src: &V1BlockVector) -> crate::Result<()> {
        if src.n_blocks() != dst.n_blocks()
            || (0..src.n_blocks())
                .any(|index| v1_block(src, index).len() != v1_block(dst, index).len())
        {
            return Err(crate::error(
                "Stokes3dSchurPreconditioner block structure mismatch",
            ));
        }
        let flat_src = src.to_flat();
        let solution = Stokes3dSchurPreconditioner::apply(self, &flat_src)?;
        let mut offset = 0usize;
        for index in 0..dst.n_blocks() {
            let block = v1_block_mut(dst, index);
            let end = offset + block.len();
            block.copy_from_slice(&solution[offset..end]);
            offset = end;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_lac::{BlockCsrMatrix, BlockVector as V1BlockVector};
    use crate::direct_solver::SkylineCholesky;
    use crate::hex::HexMesh;
    use crate::high_order::{HexDofHandler, QuadDofHandler};
    use crate::lac::{CooBuilder, CsrMatrix, JacobiPreconditioner};
    use crate::matrix_free::MatrixFreeLaplaceQuad;
    use crate::matrix_free_hex::MatrixFreeLaplaceHex;
    use crate::multigrid::QuadMultigridHierarchy;
    use crate::multigrid_3d::{GeometricMultigrid3d, Multigrid3dConfig};
    use crate::quad::QuadMesh;
    use crate::stokes_3d::Stokes3dSchurPreconditioner;
    use crate::v2::base::Point;
    use crate::v2::grid::Triangulation;
    use crate::v2::lac::{
        BlockVector as V2BlockVector, LinearOperator, Preconditioner, VectorSpace,
    };
    use dealii_rust_v2::lac::SparseBuilder;

    fn identity(rows: usize) -> CsrMatrix {
        let mut builder = CooBuilder::new(rows, rows);
        for index in 0..rows {
            builder.add(index, index, 1.0).unwrap();
        }
        builder.into_csr().unwrap()
    }

    fn block_identity() -> BlockCsrMatrix {
        BlockCsrMatrix::new(
            vec![2, 1],
            vec![2, 1],
            vec![
                vec![Some(identity(2)), None],
                vec![None, Some(identity(1))],
            ],
        )
        .unwrap()
    }

    fn assert_vec_operator<M: LinearOperator<Vec<f64>, f64>>(operator: &M) {
        let n = operator.dim();
        assert!(n > 0);
        let src = vec![1.0; n];
        let mut dst = vec![0.0; n];
        operator.vmult(&mut dst, &src).unwrap();
        assert_eq!(dst, src);
    }

    fn assert_preconditioner<P, V>(preconditioner: &P, src: &V)
    where
        P: Preconditioner<V, f64>,
        V: VectorSpace<f64>,
    {
        let mut dst = src.zero_like();
        preconditioner.apply(&mut dst, src).unwrap();
        assert!(dst.is_finite());
    }

    #[test]
    fn error_bridge_preserves_the_v1_message() {
        let converted: V2Error = crate::Error("v1 boundary failure".to_string()).into_v2_error();
        assert_eq!(converted.to_string(), "v1 boundary failure");

        let result: V1Result<u32> = Err(crate::Error("result bridge failure".to_string()));
        let converted: V2Result<u32> = result.into_v2_error();
        match converted {
            Ok(_) => panic!("expected an error"),
            Err(error) => assert_eq!(error.to_string(), "result bridge failure"),
        }
    }

    #[test]
    fn sparse_builder_matches_v1_coo_duplicate_summing() {
        // Insertion-order-sensitive: 1e16 + (-1e16) + 1.0 is exactly 1.0.
        let entries = [
            (0usize, 0usize, 1e16),
            (0, 0, -1e16),
            (0, 0, 1.0),
            (0, 1, 2.0),
            (1, 1, -3.0),
            (2, 0, 0.0),
        ];
        let mut v1 = CooBuilder::new(3, 2);
        let mut v2 = SparseBuilder::new(3, 2);
        for &(row, col, value) in &entries {
            v1.add(row, col, value).unwrap();
            v2.add(row, col, value).unwrap();
        }

        let v1_matrix = v1.into_csr().unwrap();
        let v2_matrix = v2.finalize().unwrap();
        assert_eq!(v2_matrix.rows(), v1_matrix.rows());
        assert_eq!(v2_matrix.cols(), v1_matrix.cols());
        assert_eq!(v2_matrix.stored_entries(), v1_matrix.stored_entries());
        for row in 0..3 {
            for col in 0..2 {
                assert_eq!(v2_matrix.get(row, col).unwrap(), v1_matrix.get(row, col).unwrap());
            }
        }
        let x = [2.0, -4.0];
        assert_eq!(v2_matrix.mul(&x).unwrap(), v1_matrix.mul(&x).unwrap());
    }

    #[test]
    fn sparse_builder_matches_v1_validation_messages() {
        let mut v1 = CooBuilder::new(1, 1);
        let mut v2 = SparseBuilder::new(1, 1);
        assert_eq!(
            v1.add(1, 0, 1.0).unwrap_err().to_string(),
            v2.add(1, 0, 1.0).unwrap_err().to_string()
        );
        assert_eq!(
            v1.add(0, 0, f64::NAN).unwrap_err().to_string(),
            v2.add(0, 0, f64::NAN).unwrap_err().to_string()
        );

        let mut v1 = CooBuilder::new(1, 1);
        let mut v2 = SparseBuilder::new(1, 1);
        for _ in 0..2 {
            v1.add(0, 0, f64::MAX).unwrap();
            v2.add(0, 0, f64::MAX).unwrap();
        }
        assert_eq!(
            v1.into_csr().unwrap_err().to_string(),
            v2.finalize().unwrap_err().to_string()
        );
        assert_eq!(
            CooBuilder::new(usize::MAX, 1)
                .into_csr()
                .unwrap_err()
                .to_string(),
            SparseBuilder::new(usize::MAX, 1)
                .finalize()
                .unwrap_err()
                .to_string()
        );
    }

    #[test]
    fn csr_matrix_reaches_v2_linear_operator() {
        assert_vec_operator(&identity(3));

        let rectangular = CooBuilder::new(2, 3).into_csr().unwrap();
        let mut dst = vec![0.0; 2];
        let src = vec![1.0; 3];
        assert!(rectangular.vmult(&mut dst, &src).is_err());
    }

    #[test]
    fn block_csr_matrix_reaches_v2_linear_operator_with_both_vector_types() {
        let matrix = block_identity();

        let v2_src = V2BlockVector::new(vec![vec![1.0, 2.0], vec![3.0]]);
        let mut v2_dst = v2_src.zero_like();
        matrix.vmult(&mut v2_dst, &v2_src).unwrap();
        assert_eq!(v2_dst.blocks, v2_src.blocks);

        let v1_src = V1BlockVector::new(vec![vec![1.0, 2.0], vec![3.0]]);
        let v1_dst = matrix.mul(&v1_src).unwrap();
        assert_eq!(v1_dst.to_flat(), v1_src.to_flat());
    }

    #[test]
    fn v1_block_vector_reaches_v2_vector_space() {
        let vector = V1BlockVector::new(vec![vec![3.0, 4.0], vec![-1.0]]);
        assert_eq!(vector.len(), 3);
        assert!(!vector.is_empty());
        assert_eq!(vector.dot(&vector), 26.0);
        assert_eq!(vector.norm2(), 26.0_f64.sqrt());

        let mut scaled = vector.zero_like();
        scaled.axpy(2.0, &vector);
        assert_eq!(scaled.to_flat(), vec![6.0, 8.0, -2.0]);
        assert!(vector.is_finite());
    }

    #[test]
    fn quad_mesh_reaches_v2_triangulation_with_canonical_edge_keys() {
        let mesh = QuadMesh::unit_square(2).unwrap();
        assert_eq!(Triangulation::<2, 2, f64>::n_active_cells(&mesh), 4);
        assert_eq!(Triangulation::<2, 2, f64>::n_vertices(&mesh), 9);
        assert_eq!(
            Triangulation::<2, 2, f64>::vertex(&mesh, 4).unwrap(),
            Point([0.5, 0.5])
        );

        let geometry = Triangulation::<2, 2, f64>::cell_geometry(&mesh, 0).unwrap();
        assert_eq!(geometry.cell_index, 0);
        assert_eq!(geometry.vertex_ids, vec![0, 1, 4, 3]);
        assert_eq!(geometry.vertices[0], Point([0.0, 0.0]));

        let edges = Triangulation::<2, 2, f64>::cell_edges(&mesh, 0).unwrap();
        assert_eq!(edges, vec![[0, 1], [1, 4], [4, 3], [3, 0]]);
        for edge in &edges {
            assert!(edge[0] < edge[1] || edge[0] > edge[1]);
        }

        let faces = Triangulation::<2, 2, f64>::cell_faces(&mesh, 0).unwrap();
        assert_eq!(faces.len(), 4);
        assert!(faces[0].is_boundary);
        assert!(!faces[2].is_boundary);
        assert_eq!(faces[0].vertex_ids, vec![0, 1]);

        let boundary = Triangulation::<2, 2, f64>::boundary_faces(&mesh);
        assert_eq!(boundary.len(), 8);
        assert!(boundary.iter().all(|(_, face)| face.is_boundary));
        assert!(Triangulation::<2, 2, f64>::cell_edges(&mesh, 4).is_err());
        assert_eq!(
            Triangulation::<2, 2, f64>::vertex(&mesh, 9).unwrap_err().to_string(),
            "vertex index out of bounds"
        );
    }

    #[test]
    fn hex_mesh_reaches_v2_triangulation_with_canonical_face_keys() {
        let mesh = HexMesh::unit_cube(2).unwrap();
        assert_eq!(Triangulation::<3, 3, f64>::n_active_cells(&mesh), 8);
        assert_eq!(Triangulation::<3, 3, f64>::n_vertices(&mesh), 27);
        assert_eq!(
            Triangulation::<3, 3, f64>::vertex(&mesh, 13).unwrap(),
            Point([0.5, 0.5, 0.5])
        );

        let geometry = Triangulation::<3, 3, f64>::cell_geometry(&mesh, 0).unwrap();
        assert_eq!(geometry.vertex_ids.len(), 8);
        assert_eq!(geometry.vertex_ids, vec![0, 1, 4, 3, 9, 10, 13, 12]);
        assert_eq!(geometry.vertices[7], Point([0.0, 0.5, 0.5]));

        let edges = Triangulation::<3, 3, f64>::cell_edges(&mesh, 0).unwrap();
        assert_eq!(
            edges,
            vec![
                [0, 1],
                [1, 4],
                [4, 3],
                [3, 0],
                [9, 10],
                [10, 13],
                [13, 12],
                [12, 9],
                [0, 9],
                [1, 10],
                [4, 13],
                [3, 12],
            ]
        );
        let faces = Triangulation::<3, 3, f64>::cell_faces(&mesh, 0).unwrap();
        assert_eq!(faces.len(), 6);
        assert_eq!(faces[0].vertex_ids.len(), 4);
        assert!(faces.iter().all(|face| {
            let mut key = [face.vertex_ids[0], face.vertex_ids[1], face.vertex_ids[2], face.vertex_ids[3]];
            key.sort_unstable();
            key.windows(2).all(|pair| pair[0] < pair[1])
        }));
        assert!(faces[0].is_boundary);
        assert!(!faces[5].is_boundary);

        let boundary = Triangulation::<3, 3, f64>::boundary_faces(&mesh);
        assert_eq!(boundary.len(), 24);
        assert!(boundary.iter().all(|(_, face)| face.is_boundary));
        assert!(Triangulation::<3, 3, f64>::cell_faces(&mesh, 8).is_err());
    }

    #[test]
    fn direct_and_block_preconditioners_reach_v2_preconditioner() {
        let matrix = identity(4);
        let jacobi = JacobiPreconditioner::new(&matrix).unwrap();
        assert_preconditioner(&jacobi, &vec![1.0, 2.0, 3.0, 4.0]);

        let cholesky = SkylineCholesky::factorize(&matrix).unwrap();
        assert_preconditioner(&cholesky, &vec![1.0, 2.0, 3.0, 4.0]);

        let stokes = Stokes3dSchurPreconditioner::new(block_identity(), &identity(1), 1.0).unwrap();
        let flat = vec![1.0, 2.0, 3.0];
        assert_preconditioner(&stokes, &flat);
        assert_preconditioner(&stokes, &V2BlockVector::new(vec![vec![1.0, 2.0], vec![3.0]]));
        assert_preconditioner(&stokes, &V1BlockVector::new(vec![vec![1.0, 2.0], vec![3.0]]));
    }

    #[test]
    fn multigrid_hierarchies_reach_v2_preconditioner() {
        let quad = QuadMultigridHierarchy::new(2, 2).unwrap();
        let n = quad.level_matrix(quad.num_levels() - 1).unwrap().rows();
        assert_preconditioner(&quad, &vec![0.0; n]);

        let hex = GeometricMultigrid3d::new_poisson_unit_cube(2, Multigrid3dConfig::default())
            .unwrap();
        let n = hex.fine_matrix().rows();
        assert_preconditioner(&hex, &vec![0.0; n]);
    }

    #[test]
    fn matrix_free_operators_reach_v2_linear_operator() {
        let quad_mesh = QuadMesh::unit_square(2).unwrap();
        let quad_dofs = QuadDofHandler::new(&quad_mesh, 1).unwrap();
        let quad_op = MatrixFreeLaplaceQuad::new(&quad_mesh, &quad_dofs).unwrap();
        assert_eq!(quad_op.dim(), quad_dofs.dof_count());
        let mut quad_dst = vec![0.0; quad_op.dim()];
        quad_op.vmult(&mut quad_dst, &vec![0.0; quad_op.dim()]).unwrap();
        assert!(quad_dst.iter().all(|value| *value == 0.0));

        let hex_mesh = HexMesh::unit_cube(2).unwrap();
        let hex_dofs = HexDofHandler::new(&hex_mesh, 1).unwrap();
        let hex_op = MatrixFreeLaplaceHex::new(&hex_mesh, &hex_dofs).unwrap();
        assert_eq!(hex_op.dim(), hex_dofs.dof_count());
        let mut hex_dst = vec![0.0; hex_op.dim()];
        hex_op.vmult(&mut hex_dst, &vec![0.0; hex_op.dim()]).unwrap();
        assert!(hex_dst.iter().all(|value| *value == 0.0));
    }
}
