//! Conformance checks for the optional generic scalar parameter (`T = f64` by default).

use dealii_rust_v2::base::{Point, Quadrature, Scalar, Tensor1, Tensor2};
use dealii_rust_v2::dofs::DoFHandler;
use dealii_rust_v2::fe::{FeQ, FiniteElement};
use dealii_rust_v2::fe_values::{FEValues, UpdateFlags};
use dealii_rust_v2::grid::{CellGeometry, FaceGeometry, Triangulation};
use dealii_rust_v2::lac::{self, LinearOperator, SolverControl, VectorSpace};
use dealii_rust_v2::mapping::MappingQ1;
use dealii_rust_v2::{Error, Result};

fn assert_vector_space<V: VectorSpace<T>, T: Scalar>()
where
    Vec<T>: VectorSpace<T>,
{
}

/// Diagonal operator generic over the scalar type of its vector space.
struct Diagonal<T>(Vec<T>);

impl<T: Scalar> LinearOperator<Vec<T>, T> for Diagonal<T>
where
    Vec<T>: VectorSpace<T>,
{
    fn dim(&self) -> usize {
        self.0.len()
    }

    fn vmult(&self, dst: &mut Vec<T>, src: &Vec<T>) -> Result<()> {
        if dst.len() != src.len() || src.len() != self.0.len() {
            return Err(Error("dimension mismatch".to_string()));
        }
        for ((out, &value), &diag) in dst.iter_mut().zip(src.iter()).zip(self.0.iter()) {
            *out = diag * value;
        }
        Ok(())
    }
}

#[test]
fn scalar_trait_defaults_to_f64_and_exposes_both_scalars() {
    // Omitted scalar parameters must keep resolving to f64.
    let _: Point<2> = Point([0.0, 0.0]);
    let _: Tensor2<2> = Tensor2::identity();
    assert_vector_space::<Vec<f64>, f64>();

    assert_eq!(f64::zero(), 0.0);
    assert_eq!(f32::one(), 1.0);
    assert_eq!(f64::quantize_scale(), 1e9);
    assert_eq!(f32::quantize_scale(), 1e5);
    assert!((f32::from_f64(0.5).to_f64() - 0.5).abs() < 1e-12);
    assert!((f32::from_f64(2.0).sqrt().to_f64() - 2.0_f64.sqrt()).abs() < 1e-6);
    assert!((f32::from_f64(-3.0).abs().to_f64() - 3.0).abs() < 1e-12);
    assert!((f32::from_f64(2.0).powi(3).to_f64() - 8.0).abs() < 1e-6);
    assert!((f32::from_f64(3.0).hypot(f32::from_f64(4.0)).to_f64() - 5.0).abs() < 1e-6);
    assert!(!f32::from_f64(f32::NAN as f64).is_finite());
    assert!(f32::epsilon() > 0.0 && f64::epsilon() > 0.0);
}

#[test]
fn point_and_tensor2_support_f32_without_touching_the_f64_default() {
    let origin = Point::<2, f32>::origin();
    let p = Point::<2, f32>::new([3.0, 4.0]).unwrap();
    assert_eq!(p.coords(), &[3.0, 4.0]);
    assert!((p.distance_to(origin) - 5.0).abs() < 1e-5);
    assert!(Point::<2, f32>::new([f32::NAN, 0.0]).is_err());

    let a = Tensor2::<2, f32>::new([[2.0, 0.0], [0.0, 4.0]]);
    let v = Tensor1::<2, f32>::new([3.0, 5.0]);
    let av = a.matvec(v);
    assert_eq!(av.0, [6.0, 20.0]);
    assert!((a.determinant() - 8.0).abs() < 1e-5);
    let inv = a.inverse().unwrap();
    assert!((inv.matmul(&a).0[0][0] - 1.0).abs() < 1e-5);
    assert!((inv.matmul(&a).0[1][1] - 1.0).abs() < 1e-5);
}

#[test]
fn fe_q_f32_keeps_the_kronecker_property() {
    let fe = FeQ::<2, f32>::new(2).unwrap();
    let n = fe.n_dofs_per_cell();
    assert_eq!(n, 9);
    for (j, &p) in fe.support_points().iter().enumerate() {
        for i in 0..n {
            let expected = if i == j { 1.0 } else { 0.0 };
            let value = fe.shape_value(i, 0, p);
            assert!(
                (value.to_f64() - expected).abs() < 1e-6,
                "Kronecker mismatch at ({i}, {j}): {value}"
            );
        }
    }
    let xi = Point::<2, f32>::new([0.25, 0.75]).unwrap();
    let sum: f32 = (0..n).map(|i| fe.shape_value(i, 0, xi)).sum();
    assert!((sum - 1.0).abs() < 1e-6);
}

#[test]
fn solve_cg_converges_on_a_f32_vector_space() {
    assert_vector_space::<Vec<f32>, f32>();
    let operator = Diagonal(vec![2.0_f32, 4.0_f32]);
    let rhs = vec![2.0_f32, 8.0_f32];
    let mut solution = vec![0.0_f32, 0.0_f32];
    let control = SolverControl::<f32> {
        max_iters: 100,
        tol: 1e-6,
    };
    let result = lac::solve_cg(
        &operator,
        &rhs,
        &mut solution,
        &lac::IdentityPreconditioner,
        control,
    )
    .unwrap();

    assert!((solution[0] - 1.0).abs() < 1e-5);
    assert!((solution[1] - 2.0).abs() < 1e-5);
    assert!(result.residual_norm.to_f64() <= 1e-6);
}

/// Minimal f32 triangulation used to exercise `DoFHandler<1, 1, f32>` through the public API.
struct LineF32 {
    vertices: Vec<f32>,
    cells: Vec<[usize; 2]>,
}

fn out_of_bounds() -> Error {
    Error("index out of bounds".to_string())
}

impl Triangulation<1, 1, f32> for LineF32 {
    fn n_active_cells(&self) -> usize {
        self.cells.len()
    }

    fn n_vertices(&self) -> usize {
        self.vertices.len()
    }

    fn vertex(&self, id: usize) -> Result<Point<1, f32>> {
        Point::new([self.vertices.get(id).copied().ok_or_else(out_of_bounds)?])
    }

    fn cell_geometry(&self, cell: usize) -> Result<CellGeometry<1, 1, f32>> {
        let [v0, v1] = *self.cells.get(cell).ok_or_else(out_of_bounds)?;
        Ok(CellGeometry {
            cell_index: cell,
            vertex_ids: vec![v0, v1],
            vertices: vec![self.vertex(v0)?, self.vertex(v1)?],
        })
    }

    fn cell_edges(&self, cell: usize) -> Result<Vec<[usize; 2]>> {
        if cell >= self.cells.len() {
            return Err(out_of_bounds());
        }
        Ok(Vec::new())
    }

    fn cell_faces(&self, cell: usize) -> Result<Vec<FaceGeometry<1, 1, f32>>> {
        let [v0, v1] = *self.cells.get(cell).ok_or_else(out_of_bounds)?;
        Ok(vec![
            FaceGeometry::new(0, vec![v0], v0 == 0),
            FaceGeometry::new(1, vec![v1], v1 + 1 == self.vertices.len()),
        ])
    }

    fn boundary_faces(&self) -> Vec<(usize, FaceGeometry<1, 1, f32>)> {
        let last = self.vertices.len().saturating_sub(1);
        let mut out = Vec::new();
        for (cell_index, &[v0, v1]) in self.cells.iter().enumerate() {
            if v0 == 0 {
                out.push((cell_index, FaceGeometry::new(0, vec![v0], true)));
            }
            if v1 == last {
                out.push((cell_index, FaceGeometry::new(1, vec![v1], true)));
            }
        }
        out
    }
}

#[test]
fn dof_handler_f32_quantizes_support_points_on_its_own_grid() {
    let mesh = LineF32 {
        vertices: vec![0.0, 0.5, 1.0],
        cells: vec![[0, 1], [1, 2]],
    };
    let fe = FeQ::<1, f32>::new(2).unwrap();
    let mapping = MappingQ1::<1, 1, f32>::new();
    let dh = DoFHandler::<1, 1, f32>::distribute_dofs(&mesh, &fe, &mapping).unwrap();

    assert_eq!(dh.n_dofs(), 5);
    assert_eq!(dh.dofs_per_cell(), 3);
    assert_eq!(dh.boundary_dofs().len(), 2);
    let xs: Vec<f32> = dh.dof_support_points().iter().map(|p| p.0[0]).collect();
    assert_eq!(xs, vec![0.0, 0.25, 0.5, 0.75, 1.0]);
    assert_eq!(new_default_dof_handler().n_dofs(), 2);
}

/// The omitted scalar parameter must still resolve to `f64`.
fn new_default_dof_handler() -> dealii_rust_v2::dofs::DoFHandler<1> {
    let mesh = dealii_rust_v2::grid::LineMesh::unit_interval(1).unwrap();
    let fe = FeQ::<1>::new(1).unwrap();
    DoFHandler::distribute_dofs(&mesh, &fe, &MappingQ1::<1>::new()).unwrap()
}

#[test]
fn fe_values_f32_preserves_partition_of_unity() {
    let cell = CellGeometry::<1, 1, f32> {
        cell_index: 0,
        vertex_ids: vec![0, 1],
        vertices: vec![
            Point::<1, f32>::new([0.0]).unwrap(),
            Point::<1, f32>::new([1.0]).unwrap(),
        ],
    };
    let mapping = MappingQ1::<1, 1, f32>::new();
    let fe = FeQ::<1, f32>::new(2).unwrap();
    let quadrature = Quadrature::<1, f32>::gauss_legendre(2).unwrap();
    let mut values =
        FEValues::<1, 1, f32>::new(&mapping, &fe, &quadrature, UpdateFlags::ALL).unwrap();
    values.reinit(&cell).unwrap();

    assert_eq!(values.n_quadrature_points(), 2);
    for q in 0..values.n_quadrature_points() {
        let sum: f32 = (0..values.dofs_per_cell())
            .map(|i| values.shape_value(i, q))
            .sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(values.jxw(q) > 0.0);
        let scalar = values.scalar(0);
        let scalar_sum: f32 = (0..values.dofs_per_cell())
            .map(|i| scalar.value(i, q))
            .sum();
        assert!((scalar_sum - 1.0).abs() < 1e-6);
    }
}
