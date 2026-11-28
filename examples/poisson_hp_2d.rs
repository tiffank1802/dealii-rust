//! Variable-order `hp` Poisson demonstration on a 2D `QuadMesh`
//! (RFC-0010 / ADR-0013).
//!
//! Solves `-Δu = f` for a localized Gaussian peak centred at `(0.25, 0.25)` by
//! assigning higher polynomial degrees (`Q3`/`Q4`) near the peak and lower
//! degrees (`Q1`/`Q2`) in the smooth region, enforcing exact `C^0` continuity
//! across `p`-interfaces via `AffineConstraints`.
//!
//! Usage: `cargo run --offline --example poisson_hp_2d`
use dealii_rust::{
    base::Point2,
    hp::{assemble_poisson_hp_quad, hp_quad_errors, HpQuadDofHandler},
    lac::{conjugate_gradient, CgOptions},
    quad::QuadMesh,
};

const ALPHA: f64 = 25.0;
const CX: f64 = 0.25;
const CY: f64 = 0.25;

fn exact(p: Point2) -> f64 {
    let dx = p.x - CX;
    let dy = p.y - CY;
    (-ALPHA * (dx * dx + dy * dy)).exp()
}

fn grad(p: Point2) -> [f64; 2] {
    let u = exact(p);
    [-2.0 * ALPHA * (p.x - CX) * u, -2.0 * ALPHA * (p.y - CY) * u]
}

fn source(p: Point2) -> f64 {
    let dx = p.x - CX;
    let dy = p.y - CY;
    let r2 = dx * dx + dy * dy;
    let u = exact(p);
    // -Δ(exp(-a r^2)) = (4 a - 4 a^2 r^2) exp(-a r^2)
    (4.0 * ALPHA - 4.0 * ALPHA * ALPHA * r2) * u
}

fn solve_hp(
    mesh: &QuadMesh,
    degrees: Vec<usize>,
) -> Result<(usize, usize, f64, f64), Box<dyn std::error::Error>> {
    let dofs = HpQuadDofHandler::new(mesh, degrees)?;
    let (a, b) = assemble_poisson_hp_quad(mesh, &dofs, source)?;
    let mut constraints = dofs.hp_constraints()?;
    for &bd in dofs.boundary_dofs() {
        constraints.add(bd, exact(dofs.dof_points()[bd]), &[])?;
    }
    let closed = constraints.close()?;
    let (a_red, b_red) = closed.condense(&a, &b)?;
    let (y, _) = conjugate_gradient(
        &a_red,
        &b_red,
        CgOptions {
            max_iterations: (a_red.rows() * 20).max(1000),
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )?;
    let u = closed.reconstruct(&y)?;
    let (l2, h1) = hp_quad_errors(mesh, &dofs, &u, exact, grad)?;
    Ok((dofs.dof_count(), dofs.hp_slave_count(), l2, h1))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mesh = QuadMesh::unit_square(4)?;
    let n_cells = mesh.cells().len();

    // Uniform Q1 baseline
    let (d1, s1, l2_1, h1_1) = solve_hp(&mesh, vec![1; n_cells])?;
    println!(
        "Uniform Q1:     dofs={:4} hp_slaves={:3} L2={:.4e} H1={:.4e}",
        d1, s1, l2_1, h1_1
    );

    // Graded hp distribution: Q4 near (0.25, 0.25), Q3 adjacent, Q2 mid, Q1 far
    let mut graded = Vec::with_capacity(n_cells);
    for cell in mesh.cells() {
        let cx = 0.25 * cell.iter().map(|v| mesh.vertices()[v.0].x).sum::<f64>();
        let cy = 0.25 * cell.iter().map(|v| mesh.vertices()[v.0].y).sum::<f64>();
        let dist = (cx - CX).hypot(cy - CY);
        let deg = if dist < 0.30 {
            4
        } else if dist < 0.55 {
            3
        } else if dist < 0.80 {
            2
        } else {
            1
        };
        graded.push(deg);
    }
    let (dh, sh, l2_h, h1_h) = solve_hp(&mesh, graded)?;
    println!(
        "Graded hp Q1-4: dofs={:4} hp_slaves={:3} L2={:.4e} H1={:.4e}",
        dh, sh, l2_h, h1_h
    );

    // Uniform Q4 reference
    let (d4, s4, l2_4, h1_4) = solve_hp(&mesh, vec![4; n_cells])?;
    println!(
        "Uniform Q4:     dofs={:4} hp_slaves={:3} L2={:.4e} H1={:.4e}",
        d4, s4, l2_4, h1_4
    );
    Ok(())
}
