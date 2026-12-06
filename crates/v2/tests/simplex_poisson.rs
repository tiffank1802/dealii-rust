//! End-to-end Poisson with Dirichlet boundary conditions on triangular and
//! tetrahedral meshes: assembly through `assemble_cells`, condensation with
//! `AffineConstraints`, CG, and a manufactured-solution error that decreases
//! under uniform subdivision (the subdivision helper lives in this test).
//!
//! The manufactured solution is the quadratic
//! `u(x) = sum_i x_i (1 - x_i)` with `-Laplacian(u) = 2 * DIM`, so the right-hand
//! side is constant and the degree-2 simplex quadrature integrates it exactly
//! for P1 elements. Boundary values are the exact solution at the boundary
//! support points, and the H1 error is measured with the same exact quadrature.

use std::collections::BTreeMap;

use dealii_rust_v2::base::{Point, Quadrature, Tensor1};
use dealii_rust_v2::dofs::{AffineConstraints, DoFHandler};
use dealii_rust_v2::fe::{FeQ, FeSimplex, FiniteElement};
use dealii_rust_v2::fe_values::{FEValues, UpdateFlags};
use dealii_rust_v2::grid::{SimplexTriangulation, TetrahedronMesh, TriangleMesh, Triangulation};
use dealii_rust_v2::lac::{IdentityPreconditioner, SolverControl, solve_cg};
use dealii_rust_v2::mapping::{MappingQ1, MappingSimplex};
use dealii_rust_v2::{CellContribution, Result, assemble_cells};

/// Uniform `n x n` square mesh of `[0, 1]^2`, each square split into two
/// triangles.
fn square_mesh(n: usize) -> TriangleMesh {
    assert!(n >= 1);
    let mut vertices = Vec::with_capacity((n + 1) * (n + 1));
    for j in 0..=n {
        for i in 0..=n {
            vertices.push(Point([i as f64 / n as f64, j as f64 / n as f64]));
        }
    }
    let index = |i: usize, j: usize| j * (n + 1) + i;
    let mut cells = Vec::with_capacity(2 * n * n);
    for j in 0..n {
        for i in 0..n {
            let a = index(i, j);
            let b = index(i + 1, j);
            let c = index(i, j + 1);
            let d = index(i + 1, j + 1);
            cells.push(vec![a, b, c]);
            cells.push(vec![b, d, c]);
        }
    }
    SimplexTriangulation::<2, 2, f64>::new(vertices, cells).unwrap()
}

fn edge_midpoint(
    vertices: &mut Vec<Point<2>>,
    midpoints: &mut BTreeMap<(usize, usize), usize>,
    a: usize,
    b: usize,
) -> usize {
    let key = if a < b { (a, b) } else { (b, a) };
    if let Some(&id) = midpoints.get(&key) {
        return id;
    }
    let pa = vertices[a];
    let pb = vertices[b];
    let id = vertices.len();
    vertices.push(Point([
        0.5 * (pa.0[0] + pb.0[0]),
        0.5 * (pa.0[1] + pb.0[1]),
    ]));
    midpoints.insert(key, id);
    id
}

/// Uniform midpoint subdivision of a triangle mesh: every triangle becomes
/// four similar triangles.
fn subdivide_triangles(mesh: &TriangleMesh) -> TriangleMesh {
    let mut vertices: Vec<Point<2>> = (0..mesh.n_vertices())
        .map(|vertex| mesh.vertex(vertex).unwrap())
        .collect();
    let mut midpoints = BTreeMap::new();
    let mut cells = Vec::new();
    for cell in 0..mesh.n_active_cells() {
        let ids = mesh.cell_geometry(cell).unwrap().vertex_ids;
        let (a, b, c) = (ids[0], ids[1], ids[2]);
        let ab = edge_midpoint(&mut vertices, &mut midpoints, a, b);
        let bc = edge_midpoint(&mut vertices, &mut midpoints, b, c);
        let ca = edge_midpoint(&mut vertices, &mut midpoints, c, a);
        cells.push(vec![a, ab, ca]);
        cells.push(vec![ab, b, bc]);
        cells.push(vec![ca, bc, c]);
        cells.push(vec![ab, bc, ca]);
    }
    SimplexTriangulation::<2, 2, f64>::new(vertices, cells).unwrap()
}

fn tetrahedron_midpoint(
    vertices: &mut Vec<Point<3>>,
    midpoints: &mut BTreeMap<(usize, usize), usize>,
    a: usize,
    b: usize,
) -> usize {
    let key = if a < b { (a, b) } else { (b, a) };
    if let Some(&id) = midpoints.get(&key) {
        return id;
    }
    let pa = vertices[a];
    let pb = vertices[b];
    let id = vertices.len();
    vertices.push(Point([
        0.5 * (pa.0[0] + pb.0[0]),
        0.5 * (pa.0[1] + pb.0[1]),
        0.5 * (pa.0[2] + pb.0[2]),
    ]));
    midpoints.insert(key, id);
    id
}

/// Uniform midpoint subdivision of a tetrahedral mesh: every tetrahedron
/// becomes four corner tetrahedra and four central ones.
fn subdivide_tetrahedra(mesh: &TetrahedronMesh) -> TetrahedronMesh {
    let mut vertices: Vec<Point<3>> = (0..mesh.n_vertices())
        .map(|vertex| mesh.vertex(vertex).unwrap())
        .collect();
    let mut midpoints = BTreeMap::new();
    let mut cells = Vec::new();
    for cell in 0..mesh.n_active_cells() {
        let ids = mesh.cell_geometry(cell).unwrap().vertex_ids;
        let (a, b, c, d) = (ids[0], ids[1], ids[2], ids[3]);
        let mut mid = |x, y| tetrahedron_midpoint(&mut vertices, &mut midpoints, x, y);
        let ab = mid(a, b);
        let ac = mid(a, c);
        let ad = mid(a, d);
        let bc = mid(b, c);
        let bd = mid(b, d);
        let cd = mid(c, d);
        // Corner tetrahedra.
        cells.push(vec![a, ab, ac, ad]);
        cells.push(vec![b, ab, bc, bd]);
        cells.push(vec![c, ac, bc, cd]);
        cells.push(vec![d, ad, bd, cd]);
        // Octahedron around the diagonal ab-cd, split into four tetrahedra.
        cells.push(vec![ab, cd, ac, ad]);
        cells.push(vec![ab, cd, ad, bd]);
        cells.push(vec![ab, cd, bd, bc]);
        cells.push(vec![ab, cd, bc, ac]);
    }
    SimplexTriangulation::<3, 3, f64>::new(vertices, cells).unwrap()
}

/// Assemble and solve `-Laplacian(u) = rhs` with exact Dirichlet values, then
/// return the DoF handler, the solution, and its L2 and H1-seminorm errors.
fn solve_poisson<const DIM: usize, TRI, U, G, F>(
    mesh: &TRI,
    fe: &FeSimplex<DIM>,
    exact: U,
    exact_gradient: G,
    rhs: F,
) -> Result<(DoFHandler<DIM, DIM>, Vec<f64>, f64, f64)>
where
    TRI: Triangulation<DIM, DIM, f64>,
    U: Fn(Point<DIM>) -> f64 + Sync,
    G: Fn(Point<DIM>) -> Tensor1<DIM> + Sync,
    F: Fn(Point<DIM>) -> f64 + Sync,
{
    let mapping = MappingSimplex::<DIM>::new();
    let quadrature: Quadrature<DIM> = Quadrature::<DIM>::simplex(2)?;
    let dof_handler = DoFHandler::distribute_dofs(mesh, fe, &mapping)?;

    let (matrix, right_hand_side) = assemble_cells(mesh, &dof_handler, |cell| {
        let mut values = FEValues::new(&mapping, fe, &quadrature, UpdateFlags::ALL)?;
        values.reinit(cell)?;
        let n = fe.n_dofs_per_cell();
        let mut local_matrix = vec![0.0; n * n];
        let mut local_rhs = vec![0.0; n];
        for q in 0..values.n_quadrature_points() {
            let weight = values.jxw(q);
            let source = rhs(values.quadrature_point(q));
            for i in 0..n {
                let value_i = values.shape_value(i, q);
                let gradient_i = values.shape_grad(i, q);
                local_rhs[i] += source * value_i * weight;
                for j in 0..n {
                    local_matrix[i * n + j] += gradient_i.dot(values.shape_grad(j, q)) * weight;
                }
            }
        }
        Ok(CellContribution {
            local_matrix,
            local_rhs,
        })
    })?;

    let mut constraints = AffineConstraints::<f64>::new(dof_handler.n_dofs());
    for &dof in dof_handler.boundary_dofs() {
        constraints.add_line(dof)?;
        constraints.set_inhomogeneity(dof, exact(dof_handler.dof_support_points()[dof]))?;
    }
    constraints.close()?;

    let (reduced, reduced_rhs) = constraints.condense(&matrix, &right_hand_side)?;
    let mut reduced_solution = vec![0.0; reduced.rows()];
    solve_cg(
        &reduced,
        &reduced_rhs,
        &mut reduced_solution,
        &IdentityPreconditioner,
        SolverControl {
            max_iters: 20_000,
            tol: 1e-11,
        },
    )?;
    let solution = constraints.reconstruct(&reduced_solution)?;

    let mut l2_squared = 0.0;
    let mut h1_squared = 0.0;
    let mut values = FEValues::new(&mapping, fe, &quadrature, UpdateFlags::ALL)?;
    for cell in 0..mesh.n_active_cells() {
        values.reinit(&mesh.cell_geometry(cell)?)?;
        let dofs = dof_handler.cell_dofs(cell)?;
        for q in 0..values.n_quadrature_points() {
            let weight = values.jxw(q);
            let point = values.quadrature_point(q);
            let mut value = 0.0;
            let mut gradient = Tensor1::<DIM>::zero();
            for (i, &dof) in dofs.iter().enumerate() {
                let coefficient = solution[dof];
                value += coefficient * values.shape_value(i, q);
                gradient = gradient + values.shape_grad(i, q).scale(coefficient);
            }
            let difference = value - exact(point);
            l2_squared += difference * difference * weight;
            let gradient_difference = gradient.sub(exact_gradient(point));
            h1_squared += gradient_difference.norm_sq() * weight;
        }
    }
    Ok((dof_handler, solution, l2_squared.sqrt(), h1_squared.sqrt()))
}

fn quadratic_2d(p: Point<2>) -> f64 {
    p.0[0] * (1.0 - p.0[0]) + p.0[1] * (1.0 - p.0[1])
}

fn quadratic_2d_gradient(p: Point<2>) -> Tensor1<2> {
    Tensor1([1.0 - 2.0 * p.0[0], 1.0 - 2.0 * p.0[1]])
}

fn quadratic_3d(p: Point<3>) -> f64 {
    p.0[0] * (1.0 - p.0[0]) + p.0[1] * (1.0 - p.0[1]) + p.0[2] * (1.0 - p.0[2])
}

fn quadratic_3d_gradient(p: Point<3>) -> Tensor1<3> {
    Tensor1([1.0 - 2.0 * p.0[0], 1.0 - 2.0 * p.0[1], 1.0 - 2.0 * p.0[2]])
}

#[test]
fn poisson_p1_on_triangles_converges_under_subdivision() {
    let fe = FeSimplex::<2>::new(1).unwrap();
    let mut mesh = square_mesh(2);
    let mut previous_h1 = f64::INFINITY;
    let mut previous_l2 = f64::INFINITY;
    for level in 0..3 {
        let (dof_handler, solution, l2, h1) =
            solve_poisson(&mesh, &fe, quadratic_2d, quadratic_2d_gradient, |_| 4.0).unwrap();

        // Dirichlet values are imposed exactly.
        for &dof in dof_handler.boundary_dofs() {
            let point = dof_handler.dof_support_points()[dof];
            assert!((solution[dof] - quadratic_2d(point)).abs() < 1e-9);
        }
        assert!(l2.is_finite() && h1.is_finite());
        if level > 0 {
            assert!(
                h1 < previous_h1 / 1.5,
                "H1 error must decrease like h: {h1} after {previous_h1}"
            );
            assert!(
                l2 < previous_l2 / 1.5,
                "L2 error must decrease: {l2} after {previous_l2}"
            );
        }
        previous_h1 = h1;
        previous_l2 = l2;
        mesh = subdivide_triangles(&mesh);
    }
    // The finest level must be well below the first one.
    assert!(
        previous_h1 < 0.2,
        "H1 error did not converge: {previous_h1}"
    );
}

#[test]
fn poisson_p1_on_tetrahedra_converges_under_subdivision() {
    let fe = FeSimplex::<3>::new(1).unwrap();
    let mut mesh = TetrahedronMesh::<3, f64>::unit_simplex().unwrap();
    let mut previous_h1 = f64::INFINITY;
    for level in 0..3 {
        let (_, _, _, h1) =
            solve_poisson(&mesh, &fe, quadratic_3d, quadratic_3d_gradient, |_| 6.0).unwrap();
        assert!(h1.is_finite());
        if level > 0 {
            assert!(
                h1 < previous_h1 / 1.5,
                "H1 error must decrease like h: {h1} after {previous_h1}"
            );
        }
        previous_h1 = h1;
        mesh = subdivide_tetrahedra(&mesh);
    }
    assert!(
        previous_h1 < 0.2,
        "H1 error did not converge: {previous_h1}"
    );
}

#[test]
fn p2_poisson_reproduces_a_quadratic_solution() {
    let fe = FeSimplex::<2>::new(2).unwrap();
    let mesh = square_mesh(2);
    let (dof_handler, _, l2, h1) =
        solve_poisson(&mesh, &fe, quadratic_2d, quadratic_2d_gradient, |_| 4.0).unwrap();
    assert!(dof_handler.n_dofs() > dof_handler.dofs_per_cell());
    assert!(l2 < 1e-8, "P2 L2 error: {l2}");
    assert!(h1 < 1e-6, "P2 H1 error: {h1}");

    let fe_tet = FeSimplex::<3>::new(2).unwrap();
    let mesh_tet = TetrahedronMesh::<3, f64>::unit_simplex().unwrap();
    let (_, _, l2, h1) = solve_poisson(
        &mesh_tet,
        &fe_tet,
        quadratic_3d,
        quadratic_3d_gradient,
        |_| 6.0,
    )
    .unwrap();
    assert!(l2 < 1e-8, "P2 tetrahedron L2 error: {l2}");
    assert!(h1 < 1e-6, "P2 tetrahedron H1 error: {h1}");
}

#[test]
fn boundary_dof_counts_on_the_simplex_square() {
    let mesh = square_mesh(2); // 8 triangles, 9 vertices, 8 boundary edges
    let mapping = MappingSimplex::<2>::new();

    let p1 =
        DoFHandler::distribute_dofs(&mesh, &FeSimplex::<2>::new(1).unwrap(), &mapping).unwrap();
    assert_eq!(p1.n_dofs(), 9);
    assert_eq!(p1.boundary_dofs().len(), 8);

    let p2 =
        DoFHandler::distribute_dofs(&mesh, &FeSimplex::<2>::new(2).unwrap(), &mapping).unwrap();
    assert_eq!(p2.n_dofs(), 9 + 16);
    assert_eq!(p2.boundary_dofs().len(), 8 + 8);
}

#[test]
fn poisson_rejects_invalid_spaces_and_rules() {
    let mesh = square_mesh(1);
    let hypercube_fe = FeQ::<2>::new(1).unwrap();
    let hypercube_mapping = MappingQ1::<2>::new();
    assert!(DoFHandler::distribute_dofs(&mesh, &hypercube_fe, &hypercube_mapping).is_err());

    let simplex_fe = FeSimplex::<2>::new(1).unwrap();
    assert!(DoFHandler::distribute_dofs(&mesh, &simplex_fe, &hypercube_mapping).is_err());

    assert!(Quadrature::<2>::simplex(0).is_err());
    assert!(Quadrature::<2>::simplex(3).is_err());

    // A degenerate cell is rejected by the mapping during assembly.
    let degenerate = SimplexTriangulation::<2, 2, f64>::new(
        vec![Point([0.0, 0.0]), Point([1.0, 0.0]), Point([2.0, 0.0])],
        vec![vec![0, 1, 2]],
    );
    assert!(degenerate.is_err());
}
