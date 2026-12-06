//! Public-surface conformance checks for the dimension-independent v2 API.

use dealii_rust_v2::lac::VectorSpace;
use dealii_rust_v2::{base, dofs, fe, fe_values, grid, lac, mapping};

fn assert_vector_space<V: VectorSpace>() {}

/// A minimal diagonal operator used to reach `solve_cg` through the public surface.
struct Diagonal(Vec<f64>);

impl lac::LinearOperator<Vec<f64>> for Diagonal {
    fn dim(&self) -> usize {
        self.0.len()
    }

    fn vmult(&self, dst: &mut Vec<f64>, src: &Vec<f64>) -> dealii_rust_v2::Result<()> {
        if dst.len() != src.len() || src.len() != self.0.len() {
            return Err(dealii_rust_v2::Error("dimension mismatch".to_string()));
        }
        for ((out, &value), &diag) in dst.iter_mut().zip(src.iter()).zip(self.0.iter()) {
            *out = diag * value;
        }
        Ok(())
    }
}

#[test]
fn v2_modules_expose_the_public_surface() {
    let _: Option<base::Point<1>> = None;
    let _: Option<dofs::DoFHandler<1>> = None;
    let _: Option<fe::FeQ<1>> = None;
    let _: Option<fe_values::FEValues<'static, 1>> = None;
    let _: Option<fe_values::UpdateFlags> = None;
    let _: Option<grid::LineMesh> = None;
    let _: Option<&dyn grid::Triangulation<1>> = None;
    let _: Option<lac::SolverControl> = None;
    let _: Option<mapping::MappingQ1<1>> = None;
    assert_vector_space::<Vec<f64>>();
    let _ = lac::solve_cg::<Vec<f64>, Diagonal, lac::IdentityPreconditioner, f64>;
}

#[test]
fn line_mesh_q1_fe_values_surface() {
    let mesh = grid::LineMesh::unit_interval(2).unwrap();
    let cell = grid::Triangulation::<1>::cell_geometry(&mesh, 0).unwrap();
    let element = fe::FeQ::<1>::new(1).unwrap();
    let quadrature = base::Quadrature::<1>::gauss_legendre(2).unwrap();
    let mapping = mapping::MappingQ1::<1>::new();
    let mut values =
        fe_values::FEValues::<1>::new(&mapping, &element, &quadrature, fe_values::UpdateFlags::ALL)
            .unwrap();
    values.reinit(&cell).unwrap();

    assert_eq!(values.dofs_per_cell(), 2);
    assert_eq!(values.n_quadrature_points(), 2);
    for q in 0..values.n_quadrature_points() {
        assert!(values.jxw(q) > 0.0);
        let sum: f64 = (0..values.dofs_per_cell())
            .map(|i| values.shape_value(i, q))
            .sum();
        assert!((sum - 1.0).abs() < 1e-12);
    }
}

#[test]
fn solve_cg_is_reachable_through_the_public_surface() {
    let operator = Diagonal(vec![2.0, 4.0]);
    let rhs = vec![2.0, 8.0];
    let mut solution = vec![0.0, 0.0];
    let result = lac::solve_cg(
        &operator,
        &rhs,
        &mut solution,
        &lac::IdentityPreconditioner,
        lac::SolverControl::default(),
    )
    .unwrap();

    assert!((solution[0] - 1.0).abs() < 1e-10);
    assert!((solution[1] - 2.0).abs() < 1e-10);
    assert!(result.residual_norm <= 1e-10);
    assert!(rhs.is_finite());
}
