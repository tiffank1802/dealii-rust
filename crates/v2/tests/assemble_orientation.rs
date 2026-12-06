//! Orientation-aware cell assembly.
//!
//! A local contribution is expressed in the cell's own reference frame. When a
//! global DoF is shared by cells that traverse its edge or face in opposite
//! directions, the `H(curl)` / `H(div)` Piola basis functions differ by a sign,
//! so scattering must apply `s_i * s_j` to the local matrix and `s_i` to the
//! local right-hand side, where `x_local = s * x_global` as documented by
//! [`DoFHandler::cell_dof_signs`].
//!
//! Every reference matrix below is a plain dense scatter that applies those
//! signs explicitly, independently of the assembly implementation.

use dealii_rust_v2::assemble::{CellContribution, assemble_cells, assemble_cells_signed};
use dealii_rust_v2::base::{Point, Quadrature};
use dealii_rust_v2::dofs::DoFHandler;
use dealii_rust_v2::fe::{FeNedelec, FeQ, FeRaviartThomas, FiniteElement};
use dealii_rust_v2::grid::{FlatTriangulation, LineMesh};
use dealii_rust_v2::lac::CsrMatrix;
use dealii_rust_v2::mapping::MappingQ1;

/// Reference mass matrix `\int \phi_i . \phi_j` of `fe` on the unit hypercube.
///
/// The integrand is polynomial of degree at most two per coordinate for the
/// lowest-order elements used here, so three Gauss points per axis are exact.
fn reference_mass<const DIM: usize>(fe: &dyn FiniteElement<DIM>) -> Vec<f64> {
    let quad = Quadrature::<DIM>::gauss_legendre(3).unwrap();
    let n = fe.n_dofs_per_cell();
    let mut matrix = vec![0.0; n * n];
    for (xi, &weight) in quad.points().iter().zip(quad.weights()) {
        for i in 0..n {
            for j in 0..n {
                let mut value = 0.0;
                for comp in 0..fe.n_components() {
                    value += fe.shape_value(i, comp, *xi) * fe.shape_value(j, comp, *xi);
                }
                matrix[i * n + j] += weight * value;
            }
        }
    }
    matrix
}

/// Hodge-type `H(curl)` operator `M + curl-curl` of `ND_0` on the unit square.
///
/// A pure mass matrix is block diagonal by vector component and can be blind
/// to a sign flip on a shared edge; the curl-curl term couples every pair of
/// edges and makes the operator sensitive to the orientation.
fn nd0_2d_operator(fe: &FeNedelec<2>) -> Vec<f64> {
    let mut matrix = reference_mass(fe);
    let quad = Quadrature::<2>::gauss_legendre(3).unwrap();
    let n = fe.n_dofs_per_cell();
    for (xi, &weight) in quad.points().iter().zip(quad.weights()) {
        let curl: Vec<f64> = (0..n)
            .map(|i| {
                let gx = fe.shape_grad(i, 0, *xi);
                let gy = fe.shape_grad(i, 1, *xi);
                gy.0[0] - gx.0[1]
            })
            .collect();
        for i in 0..n {
            for j in 0..n {
                matrix[i * n + j] += weight * curl[i] * curl[j];
            }
        }
    }
    matrix
}

/// Hodge-type `H(div)` operator `M + div-div` of `RT_0` on the unit cube.
///
/// The divergence term couples faces with different normal axes, so the
/// operator detects a sign flip that the component-block-diagonal mass matrix
/// alone would hide.
fn rt0_3d_operator(fe: &FeRaviartThomas<3>) -> Vec<f64> {
    let mut matrix = reference_mass(fe);
    let quad = Quadrature::<3>::gauss_legendre(3).unwrap();
    let n = fe.n_dofs_per_cell();
    for (xi, &weight) in quad.points().iter().zip(quad.weights()) {
        let divergence: Vec<f64> = (0..n)
            .map(|i| (0..3).map(|comp| fe.shape_grad(i, comp, *xi).0[comp]).sum())
            .collect();
        for i in 0..n {
            for j in 0..n {
                matrix[i * n + j] += weight * divergence[i] * divergence[j];
            }
        }
    }
    matrix
}

/// Brute-force dense scatter of one local matrix/rhs that applies the
/// `DoFHandler` signs explicitly: `A[g_i][g_j] += s_i s_j A_local[i][j]` and
/// `b[g_i] += s_i b_local[i]`.
fn signed_reference<const DIM: usize, const SPACEDIM: usize>(
    dh: &DoFHandler<DIM, SPACEDIM>,
    local_matrix: &[f64],
    local_rhs: &[f64],
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let n = dh.n_dofs();
    let n_local = dh.dofs_per_cell();
    let mut matrix = vec![vec![0.0; n]; n];
    let mut rhs = vec![0.0; n];
    for cell in 0..dh.n_cells() {
        let dofs = dh.cell_dofs(cell).unwrap();
        let signs = dh.cell_dof_signs(cell).unwrap();
        for i in 0..n_local {
            let si = signs[i] as f64;
            rhs[dofs[i]] += si * local_rhs[i];
            for j in 0..n_local {
                let sj = signs[j] as f64;
                matrix[dofs[i]][dofs[j]] += si * sj * local_matrix[i * n_local + j];
            }
        }
    }
    (matrix, rhs)
}

/// Largest absolute difference between a CSR matrix and a dense reference.
fn max_difference(matrix: &CsrMatrix, reference: &[Vec<f64>]) -> f64 {
    let mut max = 0.0_f64;
    for row in 0..matrix.rows() {
        for col in 0..matrix.cols() {
            max = max.max((matrix.get(row, col).unwrap() - reference[row][col]).abs());
        }
    }
    max
}

fn assert_symmetric(matrix: &CsrMatrix) {
    for row in 0..matrix.rows() {
        for (col, value) in matrix.row_entries(row) {
            let mirror = matrix.get(col, row).unwrap();
            assert!(
                (value - mirror).abs() <= 1e-12,
                "A[{row}][{col}] = {value} but A[{col}][{row}] = {mirror}"
            );
        }
    }
}

/// Assert `x^T A x >= 0` for the unit vectors, the constant vector, and a
/// deterministic pseudo-random family, and a positive diagonal.
fn assert_positive_semidefinite(matrix: &CsrMatrix) {
    let n = matrix.cols();
    let mut vectors: Vec<Vec<f64>> = vec![vec![1.0; n]];
    for i in 0..n {
        let mut unit = vec![0.0; n];
        unit[i] = 1.0;
        vectors.push(unit);
    }
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    for _ in 0..4 {
        let mut vector = Vec::with_capacity(n);
        for _ in 0..n {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            vector.push(((state >> 33) as f64 / (1u64 << 31) as f64) - 1.0);
        }
        vectors.push(vector);
    }
    for vector in vectors {
        let product = matrix.mul(&vector).unwrap();
        let quadratic: f64 = vector.iter().zip(&product).map(|(x, y)| x * y).sum();
        assert!(quadratic >= -1e-12, "x^T A x = {quadratic} is negative");
    }
    for i in 0..n {
        assert!(
            matrix.get(i, i).unwrap() > 0.0,
            "diagonal {i} is not positive"
        );
    }
}

/// Local DoF of `cell` whose support point equals `target`.
fn local_dof_at<const DIM: usize, const SPACEDIM: usize>(
    dh: &DoFHandler<DIM, SPACEDIM>,
    cell: usize,
    target: Point<SPACEDIM>,
) -> usize {
    let points = dh.dof_support_points();
    for (local, &dof) in dh.cell_dofs(cell).unwrap().iter().enumerate() {
        let point = points[dof];
        if point
            .0
            .iter()
            .zip(target.0.iter())
            .all(|(a, b)| (a - b).abs() <= 1e-12)
        {
            return local;
        }
    }
    panic!("no local DoF of cell {cell} at {target:?}");
}

/// Two unit squares sharing the edge `x = 1`.
///
/// The right cell is listed with a rotated vertex order, so it traverses the
/// shared edge downwards while the left cell traverses it upwards. Both cells
/// keep a positive Jacobian determinant.
fn two_quads_opposite_edges() -> FlatTriangulation<2, 2> {
    FlatTriangulation::<2, 2>::new(
        vec![
            Point([0.0, 0.0]),
            Point([1.0, 0.0]),
            Point([0.0, 1.0]),
            Point([1.0, 1.0]),
            Point([2.0, 0.0]),
            Point([2.0, 1.0]),
        ],
        vec![
            vec![0, 1, 2, 3],
            // Square [1, 2] x [0, 1] with the reference axes rotated by 90
            // degrees: local edge (0, 1) is the shared edge traversed 3 -> 1.
            vec![3, 1, 5, 4],
        ],
    )
    .unwrap()
}

/// Two unit cubes sharing the face `z = 1` in a `2 x 2 x 3` vertex lattice
/// (`id = x + 2y + 4z`).
///
/// The right cube occupies `z in [1, 2]` and reverses both tangential reference
/// axes (`local x = -global y`, `local y = -global x`), so it sees the shared
/// face with the opposite tensor orientation: the left cell's face normal is
/// `+z`, the right cell's is `-z`.
fn two_hexes_shared_face() -> FlatTriangulation<3, 3> {
    let vertices: Vec<Point<3>> = (0..12)
        .map(|id| {
            let i = id % 2;
            let j = (id / 2) % 2;
            let k = id / 4;
            Point([i as f64, j as f64, k as f64])
        })
        .collect();
    let left: Vec<usize> = vec![0, 1, 2, 3, 4, 5, 6, 7];
    let right: Vec<usize> = vec![7, 5, 6, 4, 11, 9, 10, 8];
    FlatTriangulation::<3, 3>::new(vertices, vec![left, right]).unwrap()
}

#[test]
fn nd0_two_cells_with_opposite_edge_orientation_match_signed_reference() {
    let tria = two_quads_opposite_edges();
    let fe = FeNedelec::<2>::new().unwrap();
    let dh = DoFHandler::distribute_dofs(&tria, &fe, &MappingQ1::<2>::new()).unwrap();
    assert_eq!(dh.n_dofs(), 7);

    // The shared edge is one global DoF seen in opposite local directions.
    let midpoint = Point([1.0, 0.5]);
    let left = local_dof_at(&dh, 0, midpoint);
    let right = local_dof_at(&dh, 1, midpoint);
    let (global_left, sign_left) = dh.cell_dof(0, left).unwrap();
    let (global_right, sign_right) = dh.cell_dof(1, right).unwrap();
    assert_eq!(global_left, global_right);
    assert_eq!((sign_left, sign_right), (1, -1));

    let n_local = fe.n_dofs_per_cell();
    let local = nd0_2d_operator(&fe);
    let local_rhs: Vec<f64> = (0..n_local).map(|i| 0.25 + i as f64).collect();
    let contribution = || CellContribution {
        local_matrix: local.clone(),
        local_rhs: local_rhs.clone(),
    };

    let unsigned = assemble_cells(&tria, &dh, |_| Ok(contribution())).unwrap();
    let signed = assemble_cells_signed(&tria, &dh, |_| Ok(contribution())).unwrap();

    let (reference, reference_rhs) = signed_reference(&dh, &local, &local_rhs);
    assert!(max_difference(&signed.0, &reference) <= 1e-12);
    for (value, expected) in signed.1.iter().zip(&reference_rhs) {
        assert!((value - expected).abs() <= 1e-12, "{value} != {expected}");
    }

    // The mass-like operator is symmetric positive definite, and ignoring the
    // signs is observably wrong.
    assert_symmetric(&signed.0);
    assert_positive_semidefinite(&signed.0);
    assert!(max_difference(&unsigned.0, &reference) > 1e-6);
}

#[test]
fn rt0_two_hexes_sharing_a_face_match_signed_reference() {
    let tria = two_hexes_shared_face();
    let fe = FeRaviartThomas::<3>::new().unwrap();
    let dh = DoFHandler::distribute_dofs(&tria, &fe, &MappingQ1::<3>::new()).unwrap();
    assert_eq!(dh.n_dofs(), 11);

    // The shared face is one global DoF seen with opposite orientations.
    let centroid = Point([0.5, 0.5, 1.0]);
    let left = local_dof_at(&dh, 0, centroid);
    let right = local_dof_at(&dh, 1, centroid);
    let (global_left, sign_left) = dh.cell_dof(0, left).unwrap();
    let (global_right, sign_right) = dh.cell_dof(1, right).unwrap();
    assert_eq!(global_left, global_right);
    assert_eq!((sign_left, sign_right), (1, -1));

    let n_local = fe.n_dofs_per_cell();
    let local = rt0_3d_operator(&fe);
    let local_rhs: Vec<f64> = (0..n_local).map(|i| 1.0 / (i as f64 + 1.0)).collect();
    let contribution = || CellContribution {
        local_matrix: local.clone(),
        local_rhs: local_rhs.clone(),
    };

    let unsigned = assemble_cells(&tria, &dh, |_| Ok(contribution())).unwrap();
    let signed = assemble_cells_signed(&tria, &dh, |_| Ok(contribution())).unwrap();

    let (reference, reference_rhs) = signed_reference(&dh, &local, &local_rhs);
    assert!(max_difference(&signed.0, &reference) <= 1e-12);
    for (value, expected) in signed.1.iter().zip(&reference_rhs) {
        assert!((value - expected).abs() <= 1e-12, "{value} != {expected}");
    }

    assert_symmetric(&signed.0);
    assert_positive_semidefinite(&signed.0);
    // The wrong sign would couple the shared face to the neighbour cell with
    // flipped signs, so the unsigned scatter cannot match the reference.
    assert!(max_difference(&unsigned.0, &reference) > 1e-6);
}

#[test]
fn scalar_p1_assembly_is_bit_identical_with_and_without_signs() {
    // 1D: P1 on four line cells, where every sign is +1.
    let mesh = LineMesh::unit_interval(4).unwrap();
    let fe = FeQ::<1>::new(1).unwrap();
    let dh = DoFHandler::distribute_dofs(&mesh, &fe, &MappingQ1::<1>::new()).unwrap();
    for cell in 0..dh.n_cells() {
        assert!(
            dh.cell_dof_signs(cell)
                .unwrap()
                .iter()
                .all(|&sign| sign == 1)
        );
    }
    let local = [2.0, -1.0, -1.0, 2.0];
    let rhs = [0.5, -0.25];
    let contribution = || CellContribution {
        local_matrix: local.to_vec(),
        local_rhs: rhs.to_vec(),
    };
    let unsigned = assemble_cells(&mesh, &dh, |_| Ok(contribution())).unwrap();
    let signed = assemble_cells_signed(&mesh, &dh, |_| Ok(contribution())).unwrap();
    assert_eq!(unsigned.0, signed.0);
    assert_eq!(unsigned.1, signed.1);

    // 2D: P1 on a refined unit square covers vertex-owned DoFs only.
    let mut tria = FlatTriangulation::<2, 2>::unit_hypercube().unwrap();
    tria.refine_uniformly().unwrap();
    let q1 = FeQ::<2>::new(1).unwrap();
    let dh2 = DoFHandler::distribute_dofs(&tria, &q1, &MappingQ1::<2>::new()).unwrap();
    let local2 = reference_mass(&q1);
    let rhs2: Vec<f64> = (0..q1.n_dofs_per_cell())
        .map(|i| 0.25 * (i as f64 + 1.0))
        .collect();
    let contribution2 = || CellContribution {
        local_matrix: local2.clone(),
        local_rhs: rhs2.clone(),
    };
    let unsigned2 = assemble_cells(&tria, &dh2, |_| Ok(contribution2())).unwrap();
    let signed2 = assemble_cells_signed(&tria, &dh2, |_| Ok(contribution2())).unwrap();
    assert_eq!(unsigned2.0, signed2.0);
    assert_eq!(unsigned2.1, signed2.1);
}

#[test]
fn signed_mass_assembly_on_a_refined_mesh_is_symmetric_and_positive_semidefinite() {
    let mut tria = FlatTriangulation::<2, 2>::unit_hypercube().unwrap();
    tria.refine_uniformly().unwrap(); // four cells around one interior vertex
    let fe = FeNedelec::<2>::new().unwrap();
    let dh = DoFHandler::distribute_dofs(&tria, &fe, &MappingQ1::<2>::new()).unwrap();
    let n_local = fe.n_dofs_per_cell();
    let local = nd0_2d_operator(&fe);

    let (matrix, rhs) = assemble_cells_signed(&tria, &dh, |_| {
        Ok(CellContribution {
            local_matrix: local.clone(),
            local_rhs: vec![0.0; n_local],
        })
    })
    .unwrap();

    assert_symmetric(&matrix);
    assert_positive_semidefinite(&matrix);
    assert_eq!(rhs, vec![0.0; dh.n_dofs()]);

    // The same dense signed scatter is the reference on this larger mesh too.
    let (reference, _) = signed_reference(&dh, &local, &vec![0.0; n_local]);
    assert!(max_difference(&matrix, &reference) <= 1e-12);
}

#[test]
fn invalid_assembly_inputs_return_errors() {
    let mesh = LineMesh::unit_interval(4).unwrap();
    let fe = FeQ::<1>::new(1).unwrap();
    let dh = DoFHandler::distribute_dofs(&mesh, &fe, &MappingQ1::<1>::new()).unwrap();
    let good = || CellContribution {
        local_matrix: vec![1.0; 4],
        local_rhs: vec![1.0; 2],
    };

    // The DoFHandler belongs to a different triangulation.
    let other = LineMesh::unit_interval(3).unwrap();
    assert!(assemble_cells_signed(&other, &dh, |_| Ok(good())).is_err());

    // Malformed local matrix and right-hand side sizes.
    assert!(
        assemble_cells_signed(&mesh, &dh, |_| {
            Ok(CellContribution {
                local_matrix: vec![1.0; 3],
                local_rhs: vec![1.0; 2],
            })
        })
        .is_err()
    );
    assert!(
        assemble_cells_signed(&mesh, &dh, |_| {
            Ok(CellContribution {
                local_matrix: vec![1.0; 4],
                local_rhs: vec![1.0],
            })
        })
        .is_err()
    );

    // Non-finite local entries.
    assert!(
        assemble_cells_signed(&mesh, &dh, |_| {
            Ok(CellContribution {
                local_matrix: vec![1.0, 0.0, 0.0, f64::INFINITY],
                local_rhs: vec![1.0; 2],
            })
        })
        .is_err()
    );

    // A failing per-cell closure propagates its error.
    assert!(
        assemble_cells_signed(&mesh, &dh, |cell| {
            if cell.cell_index == 1 {
                Err(dealii_rust_v2::Error("local failure".to_string()))
            } else {
                Ok(good())
            }
        })
        .is_err()
    );
}
