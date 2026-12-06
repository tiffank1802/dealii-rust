//! Conformance checks for the optional `parallel` feature.
//!
//! Every assertion compares floating-point results with `==` (bit patterns),
//! never with a tolerance: enabling the feature must not change a single bit.

use dealii_rust_v2::assemble::{CellContribution, assemble_cells};
use dealii_rust_v2::base::LineQuadraturePoint;
use dealii_rust_v2::base::gauss_legendre_1d;
use dealii_rust_v2::base::{Point, Quadrature, Tensor2};
use dealii_rust_v2::dofs::DoFHandler;
use dealii_rust_v2::fe::FeQ;
use dealii_rust_v2::fe_values::{FEValues, UpdateFlags};
use dealii_rust_v2::grid::{CellGeometry, LineMesh, Triangulation};
use dealii_rust_v2::lac::{BlockVector, VectorSpace};
use dealii_rust_v2::mapping::MappingQ1;
use dealii_rust_v2::parallel::{PARALLEL_MIN_ITEMS, par_map_indexed};

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn parallel_primitives_are_send_and_sync() {
    assert_send_sync::<CellContribution>();
    assert_send_sync::<Quadrature<2>>();
    assert_send_sync::<Point<2>>();
    assert_send_sync::<Tensor2<2>>();
    assert_send_sync::<CellGeometry<1>>();
    assert_send_sync::<DoFHandler<1>>();
}

#[test]
fn par_map_indexed_preserves_index_order_bit_for_bit() {
    // Above the threshold so the `parallel` build takes the threaded path on
    // machines with more than one available worker.
    let n = PARALLEL_MIN_ITEMS * 4;
    let values = par_map_indexed(n, |i| (i as f64) * 0.1 + f64::from((i % 7) as u32));

    let expected: Vec<f64> = (0..n)
        .map(|i| (i as f64) * 0.1 + f64::from((i % 7) as u32))
        .collect();
    assert_eq!(values, expected);
    assert_eq!(values.len(), n);
    assert!(values.iter().all(|v| v.is_finite()));

    // Small inputs stay serial in both builds and keep the same result.
    let small = par_map_indexed(3, |i| i * i);
    assert_eq!(small, vec![0, 1, 4]);
}

#[test]
fn quadrature_tensor_product_is_bit_identical_to_a_serial_reference() {
    let rule_1d = gauss_legendre_1d(4).unwrap();
    let rule = Quadrature::<3>::gauss_legendre(4).unwrap();

    let mut expected_points = Vec::new();
    let mut expected_weights = Vec::new();
    let total = rule_1d.len().pow(3);
    for linear in 0..total {
        let mut coords = [0.0; 3];
        let mut weight = 1.0;
        let mut rem = linear;
        for coord in &mut coords {
            let qp: LineQuadraturePoint = rule_1d[rem % rule_1d.len()];
            rem /= rule_1d.len();
            *coord = qp.point;
            weight *= qp.weight;
        }
        expected_points.push(Point(coords));
        expected_weights.push(weight);
    }

    assert_eq!(rule.len(), total);
    assert_eq!(rule.points(), expected_points.as_slice());
    assert_eq!(rule.weights(), expected_weights.as_slice());
}

#[test]
fn block_vector_operations_match_a_fixed_serial_reduction_order() {
    // Many blocks so the parallel build exercises multiple contiguous workers.
    let n_blocks = PARALLEL_MIN_ITEMS * 2;
    let block_len = 4;
    let make_blocks = |offset: f64| -> Vec<Vec<f64>> {
        (0..n_blocks)
            .map(|b| {
                (0..block_len)
                    .map(|j| (b as f64) * 1.0e-3 + (j as f64) + offset)
                    .collect()
            })
            .collect()
    };
    let a = BlockVector::new(make_blocks(0.0));
    let x = BlockVector::new(make_blocks(0.25));
    let alpha = 0.75_f64;

    // Explicit fixed order: block 0..n, then entry 0..block_len.
    let mut expected_dot = 0.0_f64;
    for b in 0..n_blocks {
        for j in 0..block_len {
            expected_dot += a.block(b)[j] * x.block(b)[j];
        }
    }
    assert_eq!(a.dot(&x), expected_dot);

    let mut expected_axpy = a.clone();
    for b in 0..n_blocks {
        for j in 0..block_len {
            expected_axpy.block_mut(b)[j] += alpha * x.block(b)[j];
        }
    }
    let mut actual_axpy = a.clone();
    actual_axpy.axpy(alpha, &x);
    assert_eq!(actual_axpy, expected_axpy);

    let mut expected_scale = a.clone();
    for b in 0..n_blocks {
        for j in 0..block_len {
            expected_scale.block_mut(b)[j] *= alpha;
        }
    }
    let mut actual_scale = a.clone();
    actual_scale.scale(alpha);
    assert_eq!(actual_scale, expected_scale);
}

#[test]
fn dof_handler_support_points_match_a_serial_first_seen_order() {
    let n_cells = PARALLEL_MIN_ITEMS + 6;
    let mesh = LineMesh::unit_interval(n_cells).unwrap();
    let fe = FeQ::<1>::new(2).unwrap();
    let mapping = MappingQ1::<1>::new();
    let dh = DoFHandler::<1>::distribute_dofs(&mesh, &fe, &mapping).unwrap();

    // Support points are numbered by the first cell/local DoF that sees them:
    // cell c contributes c/n, (c+0.5)/n, (c+1)/n with the frozen Q1 map.
    let mut expected_points = Vec::new();
    for c in 0..n_cells {
        let left = (c as f64) / (n_cells as f64);
        let right = ((c + 1) as f64) / (n_cells as f64);
        for xi in [0.0_f64, 0.5, 1.0] {
            let mut x = 0.0_f64;
            x += (1.0 - xi) * left;
            x += xi * right;
            if !expected_points.contains(&Point([x])) {
                expected_points.push(Point([x]));
            }
        }
    }
    assert_eq!(dh.n_cells(), n_cells);
    assert_eq!(dh.n_dofs(), 2 * n_cells + 1);
    assert_eq!(dh.dof_support_points(), expected_points.as_slice());

    let mut expected_cell_dofs = Vec::new();
    for c in 0..n_cells {
        for local in 0..3 {
            expected_cell_dofs.push(2 * c + local);
        }
    }
    let actual_cell_dofs: Vec<usize> = (0..n_cells)
        .flat_map(|c| dh.cell_dofs(c).unwrap().iter().copied())
        .collect();
    assert_eq!(actual_cell_dofs, expected_cell_dofs);
    assert_eq!(dh.boundary_dofs(), vec![0, dh.n_dofs() - 1]);
}

#[test]
fn assemble_cells_matches_a_serial_scatter_bit_for_bit() {
    let n_cells = PARALLEL_MIN_ITEMS + 6;
    let mesh = LineMesh::unit_interval(n_cells).unwrap();
    let fe = FeQ::<1>::new(1).unwrap();
    let mapping = MappingQ1::<1>::new();
    let dh = DoFHandler::<1>::distribute_dofs(&mesh, &fe, &mapping).unwrap();

    let (matrix, rhs) = assemble_cells(&mesh, &dh, |cell| {
        let c = cell.cell_index;
        Ok(CellContribution {
            local_matrix: vec![1.0 + (c as f64) * 1.0e-3, 0.5, -0.5, 2.0],
            local_rhs: vec![3.0 + c as f64, 0.25],
        })
    })
    .unwrap();

    let mut coo = dh.new_coo_builder();
    let mut expected_rhs = vec![0.0; dh.n_dofs()];
    for c in 0..n_cells {
        let dofs = dh.cell_dofs(c).unwrap();
        let local = [1.0 + (c as f64) * 1.0e-3, 0.5, -0.5, 2.0];
        let local_rhs = [3.0 + c as f64, 0.25];
        for (i, &row) in dofs.iter().enumerate() {
            expected_rhs[row] += local_rhs[i];
            for (j, &col) in dofs.iter().enumerate() {
                coo.add(row, col, local[i * 2 + j]).unwrap();
            }
        }
    }
    let expected_matrix = coo.into_csr().unwrap();

    assert_eq!(matrix.rows(), expected_matrix.rows());
    assert_eq!(matrix.cols(), expected_matrix.cols());
    assert_eq!(matrix.stored_entries(), expected_matrix.stored_entries());
    for row in 0..expected_matrix.rows() {
        for col in 0..expected_matrix.cols() {
            assert_eq!(
                matrix.get(row, col).unwrap(),
                expected_matrix.get(row, col).unwrap(),
                "matrix entry ({row}, {col})"
            );
        }
    }
    assert_eq!(rhs, expected_rhs);
}

#[test]
fn assemble_cells_with_a_locally_constructed_fe_values_is_bit_identical() {
    let n_cells = PARALLEL_MIN_ITEMS + 2;
    let mesh = LineMesh::unit_interval(n_cells).unwrap();
    let fe = FeQ::<1>::new(1).unwrap();
    let mapping = MappingQ1::<1>::new();
    let quadrature = Quadrature::<1>::gauss_legendre(2).unwrap();
    let dh = DoFHandler::<1>::distribute_dofs(&mesh, &fe, &mapping).unwrap();
    let flags = UpdateFlags::GRADIENTS | UpdateFlags::JXW;

    // Each callback builds its own evaluator: no shared FEValues state.
    let (matrix, rhs) = assemble_cells(&mesh, &dh, |cell| {
        let mut values = FEValues::<1>::new(&mapping, &fe, &quadrature, flags).unwrap();
        values.reinit(cell)?;
        let n = values.dofs_per_cell();
        let mut local = vec![0.0; n * n];
        for q in 0..values.n_quadrature_points() {
            let weight = values.jxw(q);
            for i in 0..n {
                for j in 0..n {
                    local[i * n + j] +=
                        values.shape_grad(i, q).0[0] * values.shape_grad(j, q).0[0] * weight;
                }
            }
        }
        Ok(CellContribution {
            local_matrix: local,
            local_rhs: vec![0.0; n],
        })
    })
    .unwrap();

    let mut coo = dh.new_coo_builder();
    let mut serial_values = FEValues::<1>::new(&mapping, &fe, &quadrature, flags).unwrap();
    for cell in 0..n_cells {
        serial_values
            .reinit(&mesh.cell_geometry(cell).unwrap())
            .unwrap();
        let n = serial_values.dofs_per_cell();
        let dofs = dh.cell_dofs(cell).unwrap();
        let mut local = vec![0.0; n * n];
        for q in 0..serial_values.n_quadrature_points() {
            let weight = serial_values.jxw(q);
            for i in 0..n {
                for j in 0..n {
                    local[i * n + j] += serial_values.shape_grad(i, q).0[0]
                        * serial_values.shape_grad(j, q).0[0]
                        * weight;
                }
            }
        }
        for i in 0..n {
            for j in 0..n {
                coo.add(dofs[i], dofs[j], local[i * n + j]).unwrap();
            }
        }
    }
    let expected = coo.into_csr().unwrap();
    assert_eq!(rhs, vec![0.0; dh.n_dofs()]);
    assert_eq!(matrix.stored_entries(), expected.stored_entries());
    for row in 0..expected.rows() {
        for col in 0..expected.cols() {
            assert_eq!(
                matrix.get(row, col).unwrap(),
                expected.get(row, col).unwrap(),
                "assembled entry ({row}, {col})"
            );
        }
    }
}
