//! Integration tests for the v2 matrix-free operator.
//!
//! The reference is an assembled CSR Poisson matrix built with
//! `assemble_cells`; the matrix-free operator must reproduce its action on
//! random vectors in 2D and 3D.

use std::sync::Arc;

use dealii_rust_v2::assemble::{CellContribution, assemble_cells};
use dealii_rust_v2::base::{Point, Quadrature, Tensor1};
use dealii_rust_v2::dofs::DoFHandler;
use dealii_rust_v2::fe::{FeDgq, FeQ, FiniteElement};
use dealii_rust_v2::fe_values::{FEValues, UpdateFlags};
use dealii_rust_v2::grid::{FlatTriangulation, Triangulation};
use dealii_rust_v2::lac::{LinearOperator, SparseMatrix};
use dealii_rust_v2::mapping::MappingQ1;
use dealii_rust_v2::matrix_free::MatrixFree;

const TOL: f64 = 1e-12;

/// Deterministic pseudo-random values in `[-1, 1]`.
fn pseudo_random(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = (state >> 11) as f64 / (1u64 << 53) as f64;
            2.0 * unit - 1.0
        })
        .collect()
}

fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= TOL,
        "{label}: expected {expected}, got {actual}"
    );
}

/// Unit hypercube refined `refinements` times.
fn mesh<const DIM: usize>(refinements: usize) -> FlatTriangulation<DIM> {
    let mut tria = FlatTriangulation::<DIM>::unit_hypercube().unwrap();
    tria.refine_global(refinements).unwrap();
    tria
}

/// Assemble the Poisson matrix `A_ij = sum_q JxW grad(phi_i) . grad(phi_j)`.
fn assembled_poisson<const DIM: usize>(
    tria: &FlatTriangulation<DIM>,
    dof_handler: &DoFHandler<DIM>,
    fe: &FeQ<DIM>,
    quadrature: &Quadrature<DIM>,
) -> SparseMatrix {
    let mapping = MappingQ1::<DIM>::new();
    let (matrix, _) = assemble_cells(tria, dof_handler, |cell| {
        let mut fe_values = FEValues::new(
            &mapping,
            fe,
            quadrature,
            UpdateFlags::GRADIENTS | UpdateFlags::JXW,
        )?;
        fe_values.reinit(cell)?;
        let n_local = fe.n_dofs_per_cell();
        let mut local = vec![0.0; n_local * n_local];
        for q in 0..fe_values.n_quadrature_points() {
            let jxw = fe_values.jxw(q);
            for i in 0..n_local {
                for j in 0..n_local {
                    local[i * n_local + j] +=
                        jxw * fe_values.shape_grad(i, q).dot(fe_values.shape_grad(j, q));
                }
            }
        }
        Ok(CellContribution {
            local_matrix: local,
            local_rhs: vec![0.0; n_local],
        })
    })
    .unwrap();
    matrix
}

/// Check counts and the action against the assembled CSR matrix for one
/// dimension, refinement and polynomial degree.
fn check_against_assembled<const DIM: usize>(refinements: usize, degree: usize) {
    let tria = mesh::<DIM>(refinements);
    let fe = FeQ::<DIM>::new(degree).unwrap();
    let quadrature = Quadrature::<DIM>::gauss_legendre(degree + 1).unwrap();
    let mapping = MappingQ1::<DIM>::new();
    let dof_handler = DoFHandler::distribute_dofs(&tria, &fe, &mapping).unwrap();

    let matrix_free = MatrixFree::new(
        tria.clone(),
        dof_handler.clone(),
        Arc::new(fe.clone()),
        quadrature.clone(),
        mapping,
    )
    .unwrap();

    assert_eq!(matrix_free.n_dofs(), dof_handler.n_dofs());
    assert_eq!(matrix_free.m_dofs(), dof_handler.n_dofs());
    assert_eq!(matrix_free.dofs_per_cell(), dof_handler.dofs_per_cell());
    assert_eq!(matrix_free.n_cells(), tria.n_active_cells());
    assert_eq!(matrix_free.n_quadrature_points(), quadrature.len());
    assert_eq!(matrix_free.dof_handler().n_dofs(), dof_handler.n_dofs());
    assert_eq!(
        matrix_free.triangulation().n_active_cells(),
        tria.n_active_cells()
    );
    assert_eq!(
        matrix_free.finite_element().n_dofs_per_cell(),
        fe.n_dofs_per_cell()
    );

    let matrix = assembled_poisson(&tria, &dof_handler, &fe, &quadrature);
    let n = dof_handler.n_dofs();
    for seed in [1, 7, 42] {
        let x = pseudo_random(n, seed);
        let expected = matrix.mul(&x).unwrap();
        let mut actual = vec![0.0; n];
        matrix_free.vmult(&mut actual, &x).unwrap();
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_close(a, e, &format!("DIM={DIM} seed={seed} entry {i}"));
        }

        // The LinearOperator adapter must agree with the inherent method.
        let operator: &dyn LinearOperator<Vec<f64>, f64> = &matrix_free;
        assert_eq!(operator.dim(), n);
        let mut via_trait = vec![0.0; n];
        operator.vmult(&mut via_trait, &x).unwrap();
        assert_eq!(via_trait, actual);
    }
}

#[test]
fn vmult_matches_assembled_csr_2d() {
    check_against_assembled::<2>(1, 2);
}

#[test]
fn vmult_matches_assembled_csr_3d() {
    check_against_assembled::<3>(1, 1);
}

#[test]
fn vmult_matches_assembled_csr_3d_q2() {
    check_against_assembled::<3>(0, 2);
}

#[test]
fn cell_loop_reuses_gather_scatter() {
    // A discontinuous element gives every DoF a single owning cell, so the
    // gather/scatter pair is an exact identity for an identity kernel.
    let tria = mesh::<2>(1);
    let fe = FeDgq::<2>::new(1).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let mapping = MappingQ1::<2>::new();
    let dof_handler = DoFHandler::distribute_dofs(&tria, &fe, &mapping).unwrap();
    let matrix_free = MatrixFree::new(
        tria.clone(),
        dof_handler.clone(),
        Arc::new(fe.clone()),
        quadrature.clone(),
        mapping,
    )
    .unwrap();
    let n = dof_handler.n_dofs();
    let x = pseudo_random(n, 3);

    // Identity kernel: the gather/scatter pair must reproduce the input.
    let mut identity = vec![0.0; n];
    matrix_free
        .cell_loop(&x, &mut identity, |_, u, out| {
            out.copy_from_slice(u);
            Ok(())
        })
        .unwrap();
    for (a, b) in identity.iter().zip(x.iter()) {
        assert_close(*a, *b, "identity cell loop");
    }

    // Scaling kernel.
    let mut scaled = vec![0.0; n];
    matrix_free
        .cell_loop(&x, &mut scaled, |_, u, out| {
            for (o, &value) in out.iter_mut().zip(u.iter()) {
                *o = 2.5 * value;
            }
            Ok(())
        })
        .unwrap();
    for (a, b) in scaled.iter().zip(x.iter()) {
        assert_close(*a, 2.5 * b, "scaled cell loop");
    }

    // A Poisson kernel rebuilt from FEValues inside the closure must agree
    // with the built-in vmult.
    let mut poisson = vec![0.0; n];
    matrix_free
        .cell_loop(&x, &mut poisson, |cell, u, out| {
            let geometry = tria.cell_geometry(cell)?;
            let mapping = MappingQ1::<2>::new();
            let mut fe_values = FEValues::new(
                &mapping,
                &fe,
                &quadrature,
                UpdateFlags::GRADIENTS | UpdateFlags::JXW,
            )?;
            fe_values.reinit(&geometry)?;
            out.fill(0.0);
            for q in 0..fe_values.n_quadrature_points() {
                let jxw = fe_values.jxw(q);
                let mut grad_u = Tensor1::<2>::zero();
                for i in 0..fe.n_dofs_per_cell() {
                    grad_u = grad_u + fe_values.shape_grad(i, q).scale(u[i]);
                }
                for i in 0..fe.n_dofs_per_cell() {
                    out[i] += jxw * fe_values.shape_grad(i, q).dot(grad_u);
                }
            }
            Ok(())
        })
        .unwrap();
    let mut builtin = vec![0.0; n];
    matrix_free.vmult(&mut builtin, &x).unwrap();
    for (a, b) in poisson.iter().zip(builtin.iter()) {
        assert_close(*a, *b, "Poisson cell loop");
    }
}

#[test]
fn rejects_incompatible_triangulation() {
    let coarse = mesh::<2>(1);
    let fine = mesh::<2>(2);
    let fe = FeQ::<2>::new(1).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let mapping = MappingQ1::<2>::new();
    let dof_handler = DoFHandler::distribute_dofs(&coarse, &fe, &mapping).unwrap();
    let result = MatrixFree::new(fine, dof_handler, Arc::new(fe), quadrature, mapping);
    assert!(result.is_err());
}

#[test]
fn rejects_incompatible_finite_element() {
    let tria = mesh::<2>(1);
    let fe_q1 = FeQ::<2>::new(1).unwrap();
    let fe_q2 = FeQ::<2>::new(2).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(3).unwrap();
    let mapping = MappingQ1::<2>::new();
    let dof_handler = DoFHandler::distribute_dofs(&tria, &fe_q1, &mapping).unwrap();
    let result = MatrixFree::new(tria, dof_handler, Arc::new(fe_q2), quadrature, mapping);
    assert!(result.is_err());
}

#[test]
fn rejects_quadrature_outside_reference_cell() {
    let tria = mesh::<2>(0);
    let fe = FeQ::<2>::new(1).unwrap();
    let quadrature =
        Quadrature::<2>::new(vec![Point([0.5, 0.5]), Point([1.5, 0.5])], vec![0.5, 0.5]).unwrap();
    let mapping = MappingQ1::<2>::new();
    let dof_handler = DoFHandler::distribute_dofs(&tria, &fe, &mapping).unwrap();
    let result = MatrixFree::new(tria, dof_handler, Arc::new(fe), quadrature, mapping);
    assert!(result.is_err());
}

#[test]
fn vmult_rejects_bad_dimensions_and_nonfinite_input() {
    let tria = mesh::<2>(0);
    let fe = FeQ::<2>::new(1).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let mapping = MappingQ1::<2>::new();
    let dof_handler = DoFHandler::distribute_dofs(&tria, &fe, &mapping).unwrap();
    let n = dof_handler.n_dofs();
    let matrix_free =
        MatrixFree::new(tria, dof_handler, Arc::new(fe), quadrature, mapping).unwrap();

    let x = vec![0.0; n];
    let mut wrong = vec![0.0; n - 1];
    assert!(matrix_free.vmult(&mut wrong, &x).is_err());

    let mut dst = vec![0.0; n];
    let mut nonfinite = x.clone();
    nonfinite[0] = f64::NAN;
    assert!(matrix_free.vmult(&mut dst, &nonfinite).is_err());
    assert!(
        matrix_free
            .cell_loop(&nonfinite, &mut dst, |_, _, _| Ok(()))
            .is_err()
    );
}

#[test]
fn cell_loop_propagates_kernel_errors() {
    let tria = mesh::<2>(0);
    let fe = FeQ::<2>::new(1).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let mapping = MappingQ1::<2>::new();
    let dof_handler = DoFHandler::distribute_dofs(&tria, &fe, &mapping).unwrap();
    let n = dof_handler.n_dofs();
    let matrix_free =
        MatrixFree::new(tria, dof_handler, Arc::new(fe), quadrature, mapping).unwrap();
    let x = vec![0.0; n];
    let mut dst = vec![0.0; n];
    let result = matrix_free.cell_loop(&x, &mut dst, |cell, _, _| {
        if cell == 0 {
            Err(dealii_rust_v2::Error("kernel failure".to_string()))
        } else {
            Ok(())
        }
    });
    assert!(result.is_err());
}
