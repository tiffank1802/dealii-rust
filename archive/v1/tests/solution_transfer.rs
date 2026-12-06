//! Integration tests for 2D and 3D finite-element solution transfer and
//! sparse prolongation matrices (`dealii_rust::solution_transfer`).

use dealii_rust::base::{Point2, Point3};
use dealii_rust::grid::{self, Mesh2};
use dealii_rust::hex::{self, HexMesh};
use dealii_rust::high_order::{assemble_poisson_hex_q, HexDofHandler, QuadDofHandler};
use dealii_rust::quad::{self, QuadMesh};
use dealii_rust::solution_transfer::{
    interpolate_hex, interpolate_hex_high_order, interpolate_many_quad, interpolate_mesh2,
    interpolate_quad, interpolate_quad_high_order, interpolate_tet, prolongation_matrix_hex,
    prolongation_matrix_quad,
};
use dealii_rust::tetra::{self, TetMesh};

fn linear_2d(p: Point2) -> f64 {
    2.5 * p.x - 1.75 * p.y + 0.3
}

fn linear_3d(p: Point3) -> f64 {
    2.5 * p.x - 1.75 * p.y + 0.9 * p.z - 0.4
}

fn quadratic_2d(p: Point2) -> f64 {
    1.2 * p.x * p.x - 0.7 * p.x * p.y + 2.3 * p.y * p.y - 0.4 * p.x + 1.1 * p.y + 0.5
}

fn quadratic_3d(p: Point3) -> f64 {
    1.1 * p.x * p.x + 0.8 * p.y * p.y - 0.5 * p.z * p.z + 0.4 * p.x * p.y - 0.9 * p.y * p.z
        + 0.6 * p.x * p.z
        + 1.5 * p.x
        - 0.3 * p.y
        + 0.7 * p.z
        - 0.2
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn shift_mesh2(mesh: &Mesh2, dx: f64, dy: f64) -> Mesh2 {
    let vertices = mesh
        .vertices()
        .iter()
        .map(|p| Point2::new(p.x + dx, p.y + dy).unwrap())
        .collect();
    Mesh2::new(vertices, mesh.cells().to_vec()).unwrap()
}

fn shift_quad_mesh(mesh: &QuadMesh, dx: f64, dy: f64) -> QuadMesh {
    let vertices = mesh
        .vertices()
        .iter()
        .map(|p| Point2::new(p.x + dx, p.y + dy).unwrap())
        .collect();
    QuadMesh::new(vertices, mesh.cells().to_vec()).unwrap()
}

fn shift_tet_mesh(mesh: &TetMesh, dx: f64, dy: f64, dz: f64) -> TetMesh {
    let vertices = mesh
        .vertices()
        .iter()
        .map(|p| Point3::new(p.x + dx, p.y + dy, p.z + dz).unwrap())
        .collect();
    TetMesh::new(vertices, mesh.cells().to_vec()).unwrap()
}

fn shift_hex_mesh(mesh: &HexMesh, dx: f64, dy: f64, dz: f64) -> HexMesh {
    let vertices = mesh
        .vertices()
        .iter()
        .map(|p| Point3::new(p.x + dx, p.y + dy, p.z + dz).unwrap())
        .collect();
    HexMesh::new(vertices, mesh.cells().to_vec()).unwrap()
}

#[test]
fn transfer_reproduces_linear_fields_across_all_four_mesh_families() {
    // 1. 2D Triangles (Mesh2): nested refinement + non-nested grid
    let coarse_tri = Mesh2::unit_square(2).unwrap();
    let fine_tri_nested = grid::UniformRefinement::new(&coarse_tri)
        .unwrap()
        .mesh()
        .clone();
    let fine_tri_nonnested = Mesh2::unit_square(5).unwrap();
    let u_tri: Vec<f64> = coarse_tri
        .vertices()
        .iter()
        .copied()
        .map(linear_2d)
        .collect();

    for fine in [&fine_tri_nested, &fine_tri_nonnested] {
        let transferred = interpolate_mesh2(&coarse_tri, fine, &u_tri).unwrap();
        let exact: Vec<f64> = fine.vertices().iter().copied().map(linear_2d).collect();
        assert!(max_abs_diff(&transferred, &exact) < 1e-12);
    }

    // 2. 2D Quadrilaterals (QuadMesh): nested refinement + non-nested grid
    let coarse_quad = QuadMesh::unit_square(2).unwrap();
    let fine_quad_nested = quad::UniformRefinement::new(&coarse_quad)
        .unwrap()
        .mesh()
        .clone();
    let fine_quad_nonnested = QuadMesh::unit_square(5).unwrap();
    let u_quad: Vec<f64> = coarse_quad
        .vertices()
        .iter()
        .copied()
        .map(linear_2d)
        .collect();

    for fine in [&fine_quad_nested, &fine_quad_nonnested] {
        let transferred = interpolate_quad(&coarse_quad, fine, &u_quad).unwrap();
        let exact: Vec<f64> = fine.vertices().iter().copied().map(linear_2d).collect();
        assert!(max_abs_diff(&transferred, &exact) < 1e-12);
    }

    // 3. 3D Tetrahedra (TetMesh): nested refinement + non-nested grid
    let coarse_tet = TetMesh::unit_cube(2).unwrap();
    let fine_tet_nested = tetra::UniformRefinement::new(&coarse_tet)
        .unwrap()
        .mesh()
        .clone();
    let fine_tet_nonnested = TetMesh::unit_cube(3).unwrap();
    let u_tet: Vec<f64> = coarse_tet
        .vertices()
        .iter()
        .copied()
        .map(linear_3d)
        .collect();

    for fine in [&fine_tet_nested, &fine_tet_nonnested] {
        let transferred = interpolate_tet(&coarse_tet, fine, &u_tet).unwrap();
        let exact: Vec<f64> = fine.vertices().iter().copied().map(linear_3d).collect();
        assert!(max_abs_diff(&transferred, &exact) < 1e-12);
    }

    // 4. 3D Hexahedra (HexMesh): nested refinement + non-nested grid
    let coarse_hex = HexMesh::unit_cube(2).unwrap();
    let fine_hex_nested = hex::UniformRefinement::new(&coarse_hex)
        .unwrap()
        .mesh()
        .clone();
    let fine_hex_nonnested = HexMesh::unit_cube(3).unwrap();
    let u_hex: Vec<f64> = coarse_hex
        .vertices()
        .iter()
        .copied()
        .map(linear_3d)
        .collect();

    for fine in [&fine_hex_nested, &fine_hex_nonnested] {
        let transferred = interpolate_hex(&coarse_hex, fine, &u_hex).unwrap();
        let exact: Vec<f64> = fine.vertices().iter().copied().map(linear_3d).collect();
        assert!(max_abs_diff(&transferred, &exact) < 1e-12);
    }
}

#[test]
fn transfer_high_order_reproduces_quadratic_fields_2d_and_3d() {
    // 2D Q2 on QuadMesh (both refined and non-nested)
    let coarse_quad = QuadMesh::unit_square(2).unwrap();
    let fine_quad = quad::UniformRefinement::new(&coarse_quad)
        .unwrap()
        .mesh()
        .clone();
    let fine_quad_nonnested = QuadMesh::unit_square(5).unwrap();

    let coarse_q2_2d = QuadDofHandler::new(&coarse_quad, 2).unwrap();
    let u_coarse_2d: Vec<f64> = coarse_q2_2d
        .dof_points()
        .iter()
        .copied()
        .map(quadratic_2d)
        .collect();

    for fine in [&fine_quad, &fine_quad_nonnested] {
        let fine_q2_2d = QuadDofHandler::new(fine, 2).unwrap();
        let transferred =
            interpolate_quad_high_order(&coarse_quad, &coarse_q2_2d, &fine_q2_2d, &u_coarse_2d)
                .unwrap();
        let exact: Vec<f64> = fine_q2_2d
            .dof_points()
            .iter()
            .copied()
            .map(quadratic_2d)
            .collect();
        assert!(max_abs_diff(&transferred, &exact) < 1e-11);
    }

    // 3D Q2 on HexMesh (refined)
    let coarse_hex = HexMesh::unit_cube(2).unwrap();
    let fine_hex = hex::UniformRefinement::new(&coarse_hex)
        .unwrap()
        .mesh()
        .clone();
    let coarse_q2_3d = HexDofHandler::new(&coarse_hex, 2).unwrap();
    let fine_q2_3d = HexDofHandler::new(&fine_hex, 2).unwrap();
    let u_coarse_3d: Vec<f64> = coarse_q2_3d
        .dof_points()
        .iter()
        .copied()
        .map(quadratic_3d)
        .collect();

    let transferred_3d =
        interpolate_hex_high_order(&coarse_hex, &coarse_q2_3d, &fine_q2_3d, &u_coarse_3d).unwrap();
    let exact_3d: Vec<f64> = fine_q2_3d
        .dof_points()
        .iter()
        .copied()
        .map(quadratic_3d)
        .collect();
    assert!(max_abs_diff(&transferred_3d, &exact_3d) < 1e-11);

    // 3D Q2 on a warped (non-affine) TrilinearHex mesh exercises multi-step Newton inversion
    let mut warped_verts = coarse_hex.vertices().to_vec();
    for v in &mut warped_verts {
        if (v.x - 0.5).abs() < 1e-12 && (v.y - 0.5).abs() < 1e-12 && (v.z - 0.5).abs() < 1e-12 {
            v.x += 0.04;
            v.y -= 0.03;
            v.z += 0.02;
        }
    }
    let warped_coarse = HexMesh::new(warped_verts, coarse_hex.cells().to_vec()).unwrap();
    let warped_fine = hex::UniformRefinement::new(&warped_coarse)
        .unwrap()
        .mesh()
        .clone();
    let warped_c_dofs = HexDofHandler::new(&warped_coarse, 2).unwrap();
    let warped_f_dofs = HexDofHandler::new(&warped_fine, 2).unwrap();
    let u_warped_c: Vec<f64> = warped_c_dofs
        .dof_points()
        .iter()
        .copied()
        .map(linear_3d)
        .collect();
    let u_warped_f =
        interpolate_hex_high_order(&warped_coarse, &warped_c_dofs, &warped_f_dofs, &u_warped_c)
            .unwrap();
    let exact_warped_f: Vec<f64> = warped_f_dofs
        .dof_points()
        .iter()
        .copied()
        .map(linear_3d)
        .collect();
    assert!(max_abs_diff(&u_warped_f, &exact_warped_f) < 1e-11);
}

#[test]
fn prolongation_matrix_matches_interpolation_and_preserves_energy() {
    // 2D Quad: P * u_c == interpolate_quad, interpolate_many_quad, and u_c^T A_c u_c == (P u_c)^T A_f (P u_c)
    let coarse_quad = QuadMesh::unit_square(2).unwrap();
    let fine_quad = quad::UniformRefinement::new(&coarse_quad)
        .unwrap()
        .mesh()
        .clone();

    let p_quad = prolongation_matrix_quad(&coarse_quad, &fine_quad).unwrap();
    assert_eq!(p_quad.rows(), fine_quad.vertices().len());
    assert_eq!(p_quad.cols(), coarse_quad.vertices().len());

    let u_c1: Vec<f64> = coarse_quad
        .vertices()
        .iter()
        .map(|p| (2.1 * p.x).sin() + 0.7 * p.y * p.y - 0.3 * p.x + 0.4)
        .collect();
    let u_c2: Vec<f64> = coarse_quad
        .vertices()
        .iter()
        .map(|p| (1.5 * p.x * p.y).cos() - 0.5 * p.y)
        .collect();

    let u_interp1 = interpolate_quad(&coarse_quad, &fine_quad, &u_c1).unwrap();
    let u_interp2 = interpolate_quad(&coarse_quad, &fine_quad, &u_c2).unwrap();
    let u_mat1 = p_quad.mul(&u_c1).unwrap();
    assert!(max_abs_diff(&u_interp1, &u_mat1) < 1e-13);

    let many = interpolate_many_quad(&coarse_quad, &fine_quad, &[&u_c1, &u_c2]).unwrap();
    assert_eq!(many.len(), 2);
    assert!(max_abs_diff(&many[0], &u_interp1) < 1e-13);
    assert!(max_abs_diff(&many[1], &u_interp2) < 1e-13);

    let (a_c_quad, _) = quad::assemble_poisson(&coarse_quad, |_| 0.0).unwrap();
    let (a_f_quad, _) = quad::assemble_poisson(&fine_quad, |_| 0.0).unwrap();
    let energy_c_quad = dot(&u_c1, &a_c_quad.mul(&u_c1).unwrap());
    let energy_f_quad = dot(&u_mat1, &a_f_quad.mul(&u_mat1).unwrap());
    assert!((energy_c_quad - energy_f_quad).abs() < 1e-12);

    // 3D Hex: P * u_c == interpolate_hex and u_c^T A_c u_c == (P u_c)^T A_f (P u_c)
    let coarse_hex = HexMesh::unit_cube(2).unwrap();
    let fine_hex = hex::UniformRefinement::new(&coarse_hex)
        .unwrap()
        .mesh()
        .clone();

    let p_hex = prolongation_matrix_hex(&coarse_hex, &fine_hex).unwrap();
    assert_eq!(p_hex.rows(), fine_hex.vertices().len());
    assert_eq!(p_hex.cols(), coarse_hex.vertices().len());

    let u_c_hex: Vec<f64> = coarse_hex
        .vertices()
        .iter()
        .map(|p| (1.7 * p.x).sin() + 0.6 * p.y * p.z - 0.4 * p.z + 0.25)
        .collect();
    let u_interp_hex = interpolate_hex(&coarse_hex, &fine_hex, &u_c_hex).unwrap();
    let u_mat_hex = p_hex.mul(&u_c_hex).unwrap();
    assert!(max_abs_diff(&u_interp_hex, &u_mat_hex) < 1e-13);

    let hex_c_dofs = HexDofHandler::new(&coarse_hex, 1).unwrap();
    let hex_f_dofs = HexDofHandler::new(&fine_hex, 1).unwrap();
    let (a_c_hex, _) = assemble_poisson_hex_q(&coarse_hex, &hex_c_dofs, |_| 0.0).unwrap();
    let (a_f_hex, _) = assemble_poisson_hex_q(&fine_hex, &hex_f_dofs, |_| 0.0).unwrap();
    let energy_c_hex = dot(&u_c_hex, &a_c_hex.mul(&u_c_hex).unwrap());
    let energy_f_hex = dot(&u_mat_hex, &a_f_hex.mul(&u_mat_hex).unwrap());
    assert!((energy_c_hex - energy_f_hex).abs() < 1e-12);
}

#[test]
fn transfer_rejects_invalid_inputs_and_out_of_domain_points() {
    let coarse_tri = Mesh2::unit_square(2).unwrap();
    let fine_tri = Mesh2::unit_square(3).unwrap();
    let coarse_quad = QuadMesh::unit_square(2).unwrap();
    let fine_quad = QuadMesh::unit_square(3).unwrap();
    let coarse_tet = TetMesh::unit_cube(2).unwrap();
    let fine_tet = TetMesh::unit_cube(3).unwrap();
    let coarse_hex = HexMesh::unit_cube(2).unwrap();
    let fine_hex = HexMesh::unit_cube(3).unwrap();

    let coarse_q2_2d = QuadDofHandler::new(&coarse_quad, 2).unwrap();
    let fine_q2_2d = QuadDofHandler::new(&fine_quad, 2).unwrap();
    let coarse_q2_3d = HexDofHandler::new(&coarse_hex, 2).unwrap();
    let fine_q2_3d = HexDofHandler::new(&fine_hex, 2).unwrap();

    // Mismatched lengths (too short / too long)
    assert!(interpolate_mesh2(&coarse_tri, &fine_tri, &[0.0; 2]).is_err());
    assert!(interpolate_quad(&coarse_quad, &fine_quad, &[0.0; 2]).is_err());
    assert!(
        interpolate_quad_high_order(&coarse_quad, &coarse_q2_2d, &fine_q2_2d, &[0.0; 2]).is_err()
    );
    assert!(interpolate_many_quad(&coarse_quad, &fine_quad, &[&[0.0; 2]]).is_err());
    assert!(interpolate_tet(&coarse_tet, &fine_tet, &[0.0; 2]).is_err());
    assert!(interpolate_hex(&coarse_hex, &fine_hex, &[0.0; 2]).is_err());
    assert!(
        interpolate_hex_high_order(&coarse_hex, &coarse_q2_3d, &fine_q2_3d, &[0.0; 2]).is_err()
    );

    // Non-finite values (NaN / Inf)
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut v_tri = vec![1.0; coarse_tri.vertices().len()];
        v_tri[0] = bad;
        assert!(interpolate_mesh2(&coarse_tri, &fine_tri, &v_tri).is_err());

        let mut v_quad = vec![1.0; coarse_quad.vertices().len()];
        v_quad[0] = bad;
        assert!(interpolate_quad(&coarse_quad, &fine_quad, &v_quad).is_err());
        assert!(interpolate_many_quad(&coarse_quad, &fine_quad, &[&v_quad]).is_err());

        let mut v_q2_2d = vec![1.0; coarse_q2_2d.dof_count()];
        v_q2_2d[0] = bad;
        assert!(
            interpolate_quad_high_order(&coarse_quad, &coarse_q2_2d, &fine_q2_2d, &v_q2_2d)
                .is_err()
        );

        let mut v_tet = vec![1.0; coarse_tet.vertices().len()];
        v_tet[0] = bad;
        assert!(interpolate_tet(&coarse_tet, &fine_tet, &v_tet).is_err());

        let mut v_hex = vec![1.0; coarse_hex.vertices().len()];
        v_hex[0] = bad;
        assert!(interpolate_hex(&coarse_hex, &fine_hex, &v_hex).is_err());

        let mut v_q2_3d = vec![1.0; coarse_q2_3d.dof_count()];
        v_q2_3d[0] = bad;
        assert!(
            interpolate_hex_high_order(&coarse_hex, &coarse_q2_3d, &fine_q2_3d, &v_q2_3d).is_err()
        );
    }

    // Shifted out-of-domain fine meshes (well beyond 1e-10 tolerance)
    let ok_tri = vec![1.0; coarse_tri.vertices().len()];
    let ok_quad = vec![1.0; coarse_quad.vertices().len()];
    let ok_q2_2d = vec![1.0; coarse_q2_2d.dof_count()];
    let ok_tet = vec![1.0; coarse_tet.vertices().len()];
    let ok_hex = vec![1.0; coarse_hex.vertices().len()];
    let ok_q2_3d = vec![1.0; coarse_q2_3d.dof_count()];

    let shifted_tri = shift_mesh2(&fine_tri, 1e-5, 0.0);
    assert!(interpolate_mesh2(&coarse_tri, &shifted_tri, &ok_tri).is_err());

    let shifted_quad = shift_quad_mesh(&fine_quad, 1e-5, 0.0);
    let shifted_q2_2d = QuadDofHandler::new(&shifted_quad, 2).unwrap();
    assert!(interpolate_quad(&coarse_quad, &shifted_quad, &ok_quad).is_err());
    assert!(prolongation_matrix_quad(&coarse_quad, &shifted_quad).is_err());
    assert!(interpolate_many_quad(&coarse_quad, &shifted_quad, &[&ok_quad]).is_err());
    assert!(
        interpolate_quad_high_order(&coarse_quad, &coarse_q2_2d, &shifted_q2_2d, &ok_q2_2d)
            .is_err()
    );

    let shifted_tet = shift_tet_mesh(&fine_tet, 0.0, 1e-5, 0.0);
    assert!(interpolate_tet(&coarse_tet, &shifted_tet, &ok_tet).is_err());

    let shifted_hex = shift_hex_mesh(&fine_hex, 0.0, 0.0, 1e-5);
    let shifted_q2_3d = HexDofHandler::new(&shifted_hex, 2).unwrap();
    assert!(interpolate_hex(&coarse_hex, &shifted_hex, &ok_hex).is_err());
    assert!(prolongation_matrix_hex(&coarse_hex, &shifted_hex).is_err());
    assert!(
        interpolate_hex_high_order(&coarse_hex, &coarse_q2_3d, &shifted_q2_3d, &ok_q2_3d).is_err()
    );

    // Tiny boundary perturbation within 1e-10 tolerance is accepted
    let tol_quad = shift_quad_mesh(&fine_quad, 1e-12, -1e-12);
    assert!(interpolate_quad(&coarse_quad, &tol_quad, &ok_quad).is_ok());
    let tol_hex = shift_hex_mesh(&fine_hex, 1e-12, -1e-12, 1e-12);
    assert!(interpolate_hex(&coarse_hex, &tol_hex, &ok_hex).is_ok());
}
