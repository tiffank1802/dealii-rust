//! Dimension-independent finite-element cell and face evaluation
//! (`v2::fe_values`, ADR-0014).
//!
//! Defines [`UpdateFlags`], [`FEValues`], [`FEFaceValues`], [`FaceQuadrature`],
//! [`ScalarExtractor`], and [`VectorExtractor`] for evaluating mapped shape
//! values, physical gradients, symmetric gradients, divergences, curls,
//! quadrature points, mapped weights, and outward face normals on
//! `DIM`-dimensional cells.
//!
//! All algorithms are implemented from first principles under ADR-0002 with
//! zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]
mod extractors;
mod face;

pub use extractors::*;
pub use face::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::{Point, Quadrature, SymmetricTensor2, Tensor1, Tensor2};
    use crate::fe::{FESystem, FeQ, FiniteElement};
    use crate::grid::{CellGeometry, LineMesh, Triangulation};
    use crate::mapping::{Mapping, MappingQ1};

    fn assert_close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "{a} != {b} (tol {tol})");
    }

    #[test]
    fn update_flags_bit_operations() {
        let f = UpdateFlags::VALUES | UpdateFlags::JXW;
        assert!(f.contains(UpdateFlags::VALUES));
        assert!(f.contains(UpdateFlags::JXW));
        assert!(!f.contains(UpdateFlags::GRADIENTS));
        assert!(UpdateFlags::ALL.contains(f));
        assert!(UpdateFlags::ALL.contains(UpdateFlags::QUAD_POINTS));
        assert!(!UpdateFlags::NONE.contains(UpdateFlags::VALUES));
    }

    #[test]
    fn fe_values_1d_2d_3d_volume_and_linear_reproduction() {
        // 1D segment [1.0, 4.0]
        let line = LineMesh::new(vec![1.0, 4.0], vec![[0, 1]]).unwrap();
        let map1 = MappingQ1::<1>::new();
        let fe1 = FeQ::<1>::new(2).unwrap();
        let quad1 = Quadrature::<1>::gauss_legendre(3).unwrap();
        let mut fv1 = FEValues::new(&map1, &fe1, &quad1, UpdateFlags::ALL).unwrap();
        fv1.reinit(&line.cell_geometry(0).unwrap()).unwrap();
        let vol1: f64 = (0..fv1.n_quadrature_points()).map(|q| fv1.jxw(q)).sum();
        assert_close(vol1, 3.0, 1e-13);

        // Non-affine 2D quad: area = 0.5 * ((x0-x2)*(y1-y3) - (y0-y2)*(x1-x3))?
        // Shoelace on [(0,0), (2,0), (1.8,1.5), (0.2,1.0)] = 0.5*(2*1.5 - 0*1.8 + 1.8*1.0 - 1.5*0.2) = 2.25
        let cell2 = CellGeometry {
            cell_index: 0,
            vertex_ids: vec![0, 1, 2, 3],
            vertices: vec![
                Point([0.0, 0.0]),
                Point([2.0, 0.0]),
                Point([0.2, 1.0]),
                Point([1.8, 1.5]),
            ],
        };
        let map2 = MappingQ1::<2>::new();
        let fe2 = FeQ::<2>::new(2).unwrap();
        let quad2 = Quadrature::<2>::gauss_legendre(3).unwrap();
        let mut fv2 = FEValues::new(&map2, &fe2, &quad2, UpdateFlags::ALL).unwrap();
        fv2.reinit(&cell2).unwrap();
        let area: f64 = (0..fv2.n_quadrature_points()).map(|q| fv2.jxw(q)).sum();
        assert_close(area, 2.25, 1e-13);

        // Linear polynomial reproduction: u(x, y) = 1.2 + 2.5*x - 0.7*y
        let nodal_vals: Vec<f64> = fe2
            .support_points()
            .iter()
            .map(|&xi| {
                let x = map2.transform_unit_to_real(&cell2, xi).unwrap();
                1.2 + 2.5 * x.0[0] - 0.7 * x.0[1]
            })
            .collect();

        for q in 0..fv2.n_quadrature_points() {
            let xq = fv2.quadrature_point(q);
            let mut val_sum = 0.0;
            let mut u_val = 0.0;
            let mut grad_u = Tensor1::<2>::zero();
            for (i, &ui) in nodal_vals.iter().enumerate() {
                val_sum += fv2.shape_value(i, q);
                u_val += ui * fv2.shape_value(i, q);
                grad_u = grad_u + ui * fv2.shape_grad(i, q);
            }
            assert_close(val_sum, 1.0, 1e-13);
            assert_close(u_val, 1.2 + 2.5 * xq.0[0] - 0.7 * xq.0[1], 1e-12);
            assert_close(grad_u.0[0], 2.5, 1e-12);
            assert_close(grad_u.0[1], -0.7, 1e-12);
        }

        // 3D hex cell [0,0.5]^3
        let hex_cell = CellGeometry {
            cell_index: 0,
            vertex_ids: vec![0, 1, 2, 3, 4, 5, 6, 7],
            vertices: vec![
                Point([0.0, 0.0, 0.0]),
                Point([0.5, 0.0, 0.0]),
                Point([0.0, 0.5, 0.0]),
                Point([0.5, 0.5, 0.0]),
                Point([0.0, 0.0, 0.5]),
                Point([0.5, 0.0, 0.5]),
                Point([0.0, 0.5, 0.5]),
                Point([0.5, 0.5, 0.5]),
            ],
        };
        let map3 = MappingQ1::<3>::new();
        let fe3 = FeQ::<3>::new(1).unwrap();
        let quad3 = Quadrature::<3>::gauss_legendre(2).unwrap();
        let mut fv3 = FEValues::new(&map3, &fe3, &quad3, UpdateFlags::JXW).unwrap();
        fv3.reinit(&hex_cell).unwrap();
        let vol3: f64 = (0..fv3.n_quadrature_points()).map(|q| fv3.jxw(q)).sum();
        assert_close(vol3, 0.125, 1e-13);
    }

    #[test]
    fn fe_values_scalar_and_vector_extractors() {
        let cell = CellGeometry {
            cell_index: 0,
            vertex_ids: vec![0, 1, 2, 3],
            vertices: vec![
                Point([0.0, 0.0]),
                Point([1.0, 0.0]),
                Point([0.0, 1.0]),
                Point([1.0, 1.0]),
            ],
        };
        let map2 = MappingQ1::<2>::new();
        let th2 = FESystem::<2>::taylor_hood(2).unwrap();
        let quad = Quadrature::<2>::gauss_legendre(3).unwrap();
        let mut fv = FEValues::new(&map2, &th2, &quad, UpdateFlags::ALL).unwrap();
        fv.reinit(&cell).unwrap();

        let vel = fv.vector(0);
        let pres = fv.scalar(2);

        // Affine velocity u(x, y) = [2x + 3y + 1, -x + 4y - 2], pressure p(x, y) = 5x - y + 0.5
        let mut dof_vals = vec![0.0; th2.n_dofs_per_cell()];
        for (i, &xi) in th2.support_points().iter().enumerate() {
            let x = map2.transform_unit_to_real(&cell, xi).unwrap();
            dof_vals[i] = match th2.component_of_dof(i) {
                0 => 2.0 * x.0[0] + 3.0 * x.0[1] + 1.0,
                1 => -x.0[0] + 4.0 * x.0[1] - 2.0,
                2 => 5.0 * x.0[0] - x.0[1] + 0.5,
                _ => unreachable!(),
            };
        }

        for q in 0..fv.n_quadrature_points() {
            let xq = fv.quadrature_point(q);
            let mut u = Tensor1::<2>::zero();
            let mut grad_u = Tensor2::<2>::zero();
            let mut sym_u = SymmetricTensor2::<2>::zero();
            let mut div_u = 0.0;
            let mut p = 0.0;
            let mut grad_p = Tensor1::<2>::zero();

            for (i, &val) in dof_vals.iter().enumerate() {
                u = u + val * vel.value(i, q);
                grad_u = grad_u.add(&vel.gradient(i, q).scale(val));
                sym_u = sym_u.add(&vel.symmetric_gradient(i, q).scale(val));
                div_u += val * vel.divergence(i, q);
                p += val * pres.value(i, q);
                grad_p = grad_p + val * pres.gradient(i, q);
            }

            assert_close(u.0[0], 2.0 * xq.0[0] + 3.0 * xq.0[1] + 1.0, 1e-12);
            assert_close(u.0[1], -xq.0[0] + 4.0 * xq.0[1] - 2.0, 1e-12);
            assert_close(grad_u.0[0][0], 2.0, 1e-12);
            assert_close(grad_u.0[0][1], 3.0, 1e-12);
            assert_close(grad_u.0[1][0], -1.0, 1e-12);
            assert_close(grad_u.0[1][1], 4.0, 1e-12);
            assert_close(sym_u.0[0][0], 2.0, 1e-12);
            assert_close(sym_u.0[0][1], 1.0, 1e-12);
            assert_close(sym_u.0[1][0], 1.0, 1e-12);
            assert_close(sym_u.0[1][1], 4.0, 1e-12);
            assert_close(div_u, 6.0, 1e-12);
            assert_close(p, 5.0 * xq.0[0] - xq.0[1] + 0.5, 1e-12);
            assert_close(grad_p.0[0], 5.0, 1e-12);
            assert_close(grad_p.0[1], -1.0, 1e-12);
        }
    }

    #[test]
    fn fe_values_3d_taylor_hood_extractors() {
        let cell = CellGeometry {
            cell_index: 0,
            vertex_ids: vec![0, 1, 2, 3, 4, 5, 6, 7],
            vertices: vec![
                Point([0.0, 0.0, 0.0]),
                Point([1.0, 0.0, 0.0]),
                Point([0.0, 1.0, 0.0]),
                Point([1.0, 1.0, 0.0]),
                Point([0.0, 0.0, 1.0]),
                Point([1.0, 0.0, 1.0]),
                Point([0.0, 1.0, 1.0]),
                Point([1.0, 1.0, 1.0]),
            ],
        };
        let map3 = MappingQ1::<3>::new();
        let th3 = FESystem::<3>::taylor_hood(2).unwrap();
        let quad = Quadrature::<3>::gauss_legendre(2).unwrap();
        let mut fv = FEValues::new(&map3, &th3, &quad, UpdateFlags::ALL).unwrap();
        fv.reinit(&cell).unwrap();

        let vel = fv.vector(0);
        let pres = fv.scalar(3);

        let mut div_sum = 0.0;
        let mut p_sum = 0.0;
        for q in 0..fv.n_quadrature_points() {
            for i in 0..fv.dofs_per_cell() {
                div_sum += vel.divergence(i, q);
                p_sum += pres.value(i, q);
            }
            assert_close(div_sum, 0.0, 1e-11);
            assert_close(p_sum, 1.0, 1e-12);
            div_sum = 0.0;
            p_sum = 0.0;
        }
    }
}
