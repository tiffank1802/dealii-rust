//! Element-level nonlinear mechanics assembly of `v2::physics::assembly`.
//!
//! The hyperelastic kernels are checked against the analytic internal force of
//! a linear displacement field on affine cells, against a finite-difference
//! linearization of the residual and against rigid-body motions. The J2 kernel
//! is checked against linear elasticity on an elastic path, against the yield
//! condition on a plastic path, and its algorithmic tangent against finite
//! differences with the history frozen. The element Newton driver is checked
//! for quadratic convergence on a constrained nonlinear element problem.
//!
//! Tolerances are absolute unless a test states otherwise.

use dealii_rust_v2::base::{Point, Quadrature, SymmetricTensor2, Tensor1, Tensor2};
use dealii_rust_v2::fe::{FESystem, FiniteElement};
use dealii_rust_v2::fe_values::{FEValues, UpdateFlags};
use dealii_rust_v2::grid::CellGeometry;
use dealii_rust_v2::integrators::LocalMatrix;
use dealii_rust_v2::mapping::{Mapping, MappingQ1};
use dealii_rust_v2::physics::assembly::{
    DirichletCondition, hyperelastic_element, hyperelastic_element_newton, j2_plasticity_element,
};
use dealii_rust_v2::physics::kinematics::deformation_gradient;
use dealii_rust_v2::physics::materials::{
    HyperelasticMaterial, J2Plasticity, J2State, LinearElasticity, NeoHookean, SaintVenantKirchhoff,
};
use dealii_rust_v2::physics::newton::NewtonOptions;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: expected {expected}, got {actual} (tol {tol})"
    );
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

fn unit_square() -> CellGeometry<2> {
    CellGeometry {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2, 3],
        vertices: vec![
            Point([0.0, 0.0]),
            Point([1.0, 0.0]),
            Point([0.0, 1.0]),
            Point([1.0, 1.0]),
        ],
    }
}

/// Non-affine convex quad with shoelace area `2.25`, in canonical
/// lexicographic vertex order (x fastest).
fn distorted_quad() -> CellGeometry<2> {
    CellGeometry {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2, 3],
        vertices: vec![
            Point([0.0, 0.0]),
            Point([2.0, 0.0]),
            Point([0.2, 1.0]),
            Point([1.8, 1.5]),
        ],
    }
}

fn unit_cube() -> CellGeometry<3> {
    CellGeometry {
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
    }
}

/// Mildly distorted hex with a positive Jacobian everywhere.
fn distorted_hex() -> CellGeometry<3> {
    let mut cell = unit_cube();
    cell.vertices[1] = Point([1.05, -0.02, 0.01]);
    cell.vertices[6] = Point([0.1, 1.05, 0.95]);
    cell.vertices[7] = Point([1.1, 0.9, 1.15]);
    cell
}

fn evaluate<'a, const DIM: usize>(
    mapping: &'a MappingQ1<DIM>,
    fe: &'a dyn FiniteElement<DIM>,
    quadrature: &'a Quadrature<DIM>,
    cell: &CellGeometry<DIM>,
) -> FEValues<'a, DIM, DIM, f64> {
    let mut fe_values = FEValues::new(
        mapping,
        fe,
        quadrature,
        UpdateFlags::GRADIENTS | UpdateFlags::JXW,
    )
    .expect("valid FEValues");
    fe_values.reinit(cell).expect("valid cell");
    fe_values
}

/// Local DoF values of the linear displacement field
/// `u(x) = offset + gradient * x` on the `(FeQ)^DIM` element.
fn linear_field_dofs<const DIM: usize>(
    fe: &FESystem<DIM>,
    mapping: &MappingQ1<DIM>,
    cell: &CellGeometry<DIM>,
    gradient: &Tensor2<DIM>,
    offset: &Tensor1<DIM>,
) -> Vec<f64> {
    (0..fe.n_dofs_per_cell())
        .map(|i| {
            let component = fe.component_of_dof(i);
            let x = mapping
                .transform_unit_to_real(cell, fe.support_points()[i])
                .expect("valid support point");
            let mut value = offset.0[component];
            for d in 0..DIM {
                value += gradient.0[component][d] * x.0[d];
            }
            value
        })
        .collect()
}

/// Local DoF values of the rigid motion `u(x) = (rotation - I) x + translation`.
fn rigid_field_dofs<const DIM: usize>(
    fe: &FESystem<DIM>,
    mapping: &MappingQ1<DIM>,
    cell: &CellGeometry<DIM>,
    rotation: &Tensor2<DIM>,
    translation: &Tensor1<DIM>,
) -> Vec<f64> {
    let gradient = rotation.add(&Tensor2::identity().scale(-1.0));
    linear_field_dofs(fe, mapping, cell, &gradient, translation)
}

fn rotation_2d(angle: f64) -> Tensor2<2> {
    let (c, s) = (angle.cos(), angle.sin());
    Tensor2::new([[c, -s], [s, c]])
}

fn rotation_3d(axis: [f64; 3], angle: f64) -> Tensor2<3> {
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let [x, y, z] = axis.map(|component| component / norm);
    let (c, s) = (angle.cos(), angle.sin());
    let t = 1.0 - c;
    Tensor2::new([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ])
}

// ---------------------------------------------------------------------------
// Hyperelastic kernels
// ---------------------------------------------------------------------------

/// Exact integral over the unit hypercube of the physical gradient of the
/// scalar Q1 shape function attached to local DoF `i` of `(FeQ)^DIM`:
/// `int d N_i / d x_d = (+-1) * (1/2)^(DIM-1)` with the sign given by whether
/// the support point sits at `x_d = 1`.
fn q1_gradient_integral<const DIM: usize>(fe: &FESystem<DIM>, i: usize) -> Tensor1<DIM> {
    let point = fe.support_points()[i];
    let mut integral = [0.0; DIM];
    for d in 0..DIM {
        let sign = if point.0[d] == 1.0 { 1.0 } else { -1.0 };
        let mut value = sign;
        for e in 0..DIM {
            if e != d {
                value *= 0.5;
            }
        }
        integral[d] = value;
    }
    Tensor1::new(integral)
}

/// For a linear displacement field on the unit hypercube the deformation
/// gradient is constant, so `R_i = P : int grad phi_i dx` exactly with
/// `P = dW/dF` at that constant gradient.
fn check_affine_internal_force<const DIM: usize, M: HyperelasticMaterial<DIM, f64>>(
    cell: &CellGeometry<DIM>,
    material: &M,
) {
    let mapping = MappingQ1::<DIM>::new();
    let fe = FESystem::<DIM>::vector_q(1).expect("vector Q1");
    let quadrature = Quadrature::<DIM>::gauss_legendre(2).expect("Gauss rule");
    let fe_values = evaluate(&mapping, &fe, &quadrature, cell);

    let mut gradient = Tensor2::<DIM>::zero();
    let mut offset = Tensor1::<DIM>::zero();
    for i in 0..DIM {
        offset.0[i] = 0.3 * i as f64 - 0.1;
        for j in 0..DIM {
            gradient.0[i][j] =
                0.05 * (i as f64 + 1.0) - 0.03 * j as f64 + if i == j { 0.08 } else { 0.0 };
        }
    }
    let dofs = linear_field_dofs(&fe, &mapping, cell, &gradient, &offset);
    let response = hyperelastic_element(&fe_values, 0, material, &dofs).expect("valid assembly");

    let deformation = deformation_gradient(&gradient);
    let pk1 = material
        .pk1_stress_and_tangent(&deformation)
        .expect("admissible deformation")
        .0;
    let mut net_force = Tensor1::<DIM>::zero();
    for i in 0..fe_values.dofs_per_cell() {
        let component = fe.component_of_dof(i);
        let integral = q1_gradient_integral(&fe, i);
        let mut expected = 0.0;
        for d in 0..DIM {
            expected += pk1.0[component][d] * integral.0[d];
        }
        assert_close(
            response.residual[i],
            expected,
            1e-11,
            "analytic internal force",
        );
        net_force.0[component] += response.residual[i];
    }
    // A constant stress state is self-equilibrated: the net force vanishes.
    for d in 0..DIM {
        assert_close(net_force.0[d], 0.0, 1e-11, "net internal force");
    }
}

#[test]
fn hyperelastic_residual_matches_analytic_internal_force() {
    check_affine_internal_force(
        &unit_square(),
        &SaintVenantKirchhoff::<2>::new(2.5, 1.7).unwrap(),
    );
    check_affine_internal_force(&unit_square(), &NeoHookean::<2>::new(2.5, 1.7).unwrap());
    check_affine_internal_force(
        &unit_cube(),
        &SaintVenantKirchhoff::<3>::new(2.5, 1.7).unwrap(),
    );
    check_affine_internal_force(&unit_cube(), &NeoHookean::<3>::new(2.5, 1.7).unwrap());
}

fn check_tangent_finite_differences<const DIM: usize, M: HyperelasticMaterial<DIM, f64>>(
    cell: &CellGeometry<DIM>,
    material: &M,
) {
    let mapping = MappingQ1::<DIM>::new();
    let fe = FESystem::<DIM>::vector_q(1).expect("vector Q1");
    let quadrature = Quadrature::<DIM>::gauss_legendre(3).expect("Gauss rule");
    let fe_values = evaluate(&mapping, &fe, &quadrature, cell);
    let n_dofs = fe_values.dofs_per_cell();

    let dofs: Vec<f64> = (0..n_dofs)
        .map(|i| 0.04 * ((i as f64 + 1.0) * 0.9).sin() + 0.003 * i as f64)
        .collect();
    let response = hyperelastic_element(&fe_values, 0, material, &dofs).expect("valid assembly");

    let h = 1e-6;
    for j in 0..n_dofs {
        let mut plus = dofs.clone();
        let mut minus = dofs.clone();
        plus[j] += h;
        minus[j] -= h;
        let r_plus = hyperelastic_element(&fe_values, 0, material, &plus)
            .expect("valid assembly")
            .residual;
        let r_minus = hyperelastic_element(&fe_values, 0, material, &minus)
            .expect("valid assembly")
            .residual;
        for i in 0..n_dofs {
            let finite_difference = (r_plus[i] - r_minus[i]) / (2.0 * h);
            let analytic = response.tangent[(i, j)];
            assert!(
                (finite_difference - analytic).abs() <= 1e-6 * (1.0 + analytic.abs()),
                "tangent ({i},{j}): analytic {analytic}, finite difference {finite_difference}"
            );
        }
    }
    // The hyperelastic tangent is symmetric.
    for i in 0..n_dofs {
        for j in 0..i {
            assert_close(
                response.tangent[(i, j)],
                response.tangent[(j, i)],
                1e-12,
                "tangent symmetry",
            );
        }
    }
}

#[test]
fn hyperelastic_tangent_matches_finite_differences() {
    check_tangent_finite_differences(
        &distorted_quad(),
        &SaintVenantKirchhoff::<2>::new(2.5, 1.7).unwrap(),
    );
    check_tangent_finite_differences(&distorted_quad(), &NeoHookean::<2>::new(2.5, 1.7).unwrap());
    check_tangent_finite_differences(
        &distorted_hex(),
        &SaintVenantKirchhoff::<3>::new(2.5, 1.7).unwrap(),
    );
    check_tangent_finite_differences(&distorted_hex(), &NeoHookean::<3>::new(2.5, 1.7).unwrap());
}

fn check_rigid_body_residual<const DIM: usize, M: HyperelasticMaterial<DIM, f64>>(
    cell: &CellGeometry<DIM>,
    material: &M,
    rotation: Tensor2<DIM>,
    translation: Tensor1<DIM>,
) {
    let mapping = MappingQ1::<DIM>::new();
    let fe = FESystem::<DIM>::vector_q(1).expect("vector Q1");
    let quadrature = Quadrature::<DIM>::gauss_legendre(2).expect("Gauss rule");
    let fe_values = evaluate(&mapping, &fe, &quadrature, cell);
    let dofs = rigid_field_dofs(&fe, &mapping, cell, &rotation, &translation);
    let response = hyperelastic_element(&fe_values, 0, material, &dofs).expect("valid assembly");
    for (i, &value) in response.residual.iter().enumerate() {
        assert!(
            value.abs() <= 1e-10,
            "rigid motion residual entry {i} = {value} must vanish"
        );
    }
}

#[test]
fn hyperelastic_rigid_body_motions_have_zero_residual() {
    let translation_2d = Tensor1::new([0.3, -0.7]);
    let rotation_2d = rotation_2d(0.4);
    check_rigid_body_residual(
        &distorted_quad(),
        &SaintVenantKirchhoff::<2>::new(2.5, 1.7).unwrap(),
        rotation_2d,
        translation_2d,
    );
    check_rigid_body_residual(
        &distorted_quad(),
        &NeoHookean::<2>::new(2.5, 1.7).unwrap(),
        rotation_2d,
        translation_2d,
    );
    let translation_3d = Tensor1::new([0.1, 0.2, -0.3]);
    for axis in [[1.0, 0.0, 0.0], [0.3, -0.5, 0.8]] {
        let rotation_3d = rotation_3d(axis, 0.6);
        check_rigid_body_residual(
            &distorted_hex(),
            &SaintVenantKirchhoff::<3>::new(2.5, 1.7).unwrap(),
            rotation_3d,
            translation_3d,
        );
        check_rigid_body_residual(
            &distorted_hex(),
            &NeoHookean::<3>::new(2.5, 1.7).unwrap(),
            rotation_3d,
            translation_3d,
        );
    }
}

// ---------------------------------------------------------------------------
// Element Newton driver
// ---------------------------------------------------------------------------

/// Assert that the residual norms show quadratic convergence: every step
/// decreases the norm and, once the asymptotic regime is reached, the next
/// norm is bounded by a constant times the square of the current one.
fn assert_quadratic_convergence(norms: &[f64]) {
    assert!(
        norms.len() >= 3,
        "need at least three iterates, got {norms:?}"
    );
    // The first step may overshoot on a strongly nonlinear problem; from the
    // second iterate on, Newton must decrease the residual.
    for pair in norms.windows(2).skip(1) {
        assert!(
            pair[1] <= pair[0],
            "residual norms must decrease: {norms:?}"
        );
    }
    for k in 0..norms.len() - 1 {
        assert!(
            norms[k + 1] <= 100.0 * norms[k] * norms[k] + 1e-14,
            "no quadratic decay at step {k} in {norms:?}"
        );
    }
}

#[test]
fn element_newton_converges_quadratically() {
    let mapping = MappingQ1::<2>::new();
    let fe = FESystem::<2>::vector_q(1).expect("vector Q1");
    let quadrature = Quadrature::<2>::gauss_legendre(3).expect("Gauss rule");
    let fe_values = evaluate(&mapping, &fe, &quadrature, &distorted_quad());
    let material = SaintVenantKirchhoff::<2>::new(2.5, 1.7).unwrap();
    let options = NewtonOptions::<f64>::new(1e-12, 25).unwrap();

    // A smooth target field whose values are prescribed on three DoFs that
    // remove the two translations and the rotation of the element.
    let n_dofs = fe_values.dofs_per_cell();
    let target: Vec<f64> = (0..n_dofs)
        .map(|i| {
            let x = mapping
                .transform_unit_to_real(&distorted_quad(), fe.support_points()[i])
                .unwrap();
            0.03 * x.0[0] - 0.02 * x.0[1] + 0.01 * x.0[0] * x.0[1]
        })
        .collect();
    let dirichlet = vec![
        DirichletCondition {
            dof: 0,
            value: target[0],
        },
        DirichletCondition {
            dof: 4,
            value: target[4],
        },
        DirichletCondition {
            dof: 5,
            value: target[5],
        },
    ];

    let trace = hyperelastic_element_newton(
        &fe_values,
        0,
        &material,
        &options,
        Tensor1::new([0.0; 8]),
        &dirichlet,
    )
    .expect("element Newton must converge");

    assert!(
        trace.solution.residual.norm() <= 1e-12,
        "final residual {}",
        trace.solution.residual.norm()
    );
    assert!(
        trace.solution.iterations <= 8,
        "quadratic convergence needs few iterations, took {}",
        trace.solution.iterations
    );
    for condition in &dirichlet {
        assert_close(
            trace.solution.solution.0[condition.dof],
            condition.value,
            1e-12,
            "prescribed DoF",
        );
    }
    assert_quadratic_convergence(&trace.residual_norms);
}

// ---------------------------------------------------------------------------
// J2 plasticity kernel
// ---------------------------------------------------------------------------

fn check_j2_elastic_limit<const DIM: usize>(cell: &CellGeometry<DIM>) {
    let mapping = MappingQ1::<DIM>::new();
    let fe = FESystem::<DIM>::vector_q(1).expect("vector Q1");
    let quadrature = Quadrature::<DIM>::gauss_legendre(2).expect("Gauss rule");
    let fe_values = evaluate(&mapping, &fe, &quadrature, cell);
    let n_dofs = fe_values.dofs_per_cell();
    let (lambda, mu) = (2.5, 1.7);
    let material = J2Plasticity::<DIM>::new(lambda, mu, 0.5, 2.0).unwrap();
    let linear = LinearElasticity::<DIM>::new(lambda, mu).unwrap();

    // Small strains well below the yield stress.
    let dofs: Vec<f64> = (0..n_dofs)
        .map(|i| 1e-3 * ((i as f64 + 1.0) * 0.6).cos())
        .collect();
    let response = j2_plasticity_element(&fe_values, 0, &material, &dofs, &[]).unwrap();

    let vector = fe_values.vector(0);
    let mut residual = vec![0.0; n_dofs];
    let mut tangent = LocalMatrix::<f64>::zero(n_dofs, n_dofs);
    for q in 0..fe_values.n_quadrature_points() {
        let weight = fe_values.jxw(q);
        let mut strain = SymmetricTensor2::<DIM>::zero();
        for i in 0..n_dofs {
            strain = strain.add(&vector.symmetric_gradient(i, q).scale(dofs[i]));
        }
        let (stress, elasticity) = linear.stress_and_tangent(&strain);
        for i in 0..n_dofs {
            let grad_i = vector.symmetric_gradient(i, q);
            residual[i] += weight * stress.double_contract(&grad_i);
            for j in 0..n_dofs {
                let grad_j = vector.symmetric_gradient(j, q);
                let contracted = elasticity.double_contract_symmetric(&grad_j);
                tangent[(i, j)] += weight * contracted.double_contract(&grad_i.as_tensor2());
            }
        }
    }

    assert!(
        response.yielded.iter().all(|&yielded| !yielded),
        "the elastic path must not yield"
    );
    for i in 0..n_dofs {
        assert_close(response.residual[i], residual[i], 1e-12, "elastic residual");
        for j in 0..n_dofs {
            assert_close(
                response.tangent[(i, j)],
                tangent[(i, j)],
                1e-12,
                "elastic tangent",
            );
        }
    }
}

#[test]
fn j2_elastic_path_matches_linear_elasticity() {
    check_j2_elastic_limit(&unit_square());
    check_j2_elastic_limit(&unit_cube());
}

fn check_j2_tangent_finite_differences<const DIM: usize>(
    cell: &CellGeometry<DIM>,
    history: &[J2State<DIM>],
) {
    let mapping = MappingQ1::<DIM>::new();
    let fe = FESystem::<DIM>::vector_q(1).expect("vector Q1");
    let quadrature = Quadrature::<DIM>::gauss_legendre(3).expect("Gauss rule");
    let fe_values = evaluate(&mapping, &fe, &quadrature, cell);
    let n_dofs = fe_values.dofs_per_cell();
    let material = J2Plasticity::<DIM>::new(2.5, 1.7, 0.05, 1.0).unwrap();

    let dofs: Vec<f64> = (0..n_dofs)
        .map(|i| 0.12 * ((i as f64 + 1.0) * 0.7).sin() + 0.02 * i as f64)
        .collect();
    let response =
        j2_plasticity_element(&fe_values, 0, &material, &dofs, history).expect("valid assembly");
    assert!(
        response.yielded.iter().any(|&yielded| yielded),
        "the loading path must yield somewhere"
    );

    let h = 1e-7;
    for j in 0..n_dofs {
        let mut plus = dofs.clone();
        let mut minus = dofs.clone();
        plus[j] += h;
        minus[j] -= h;
        let r_plus = j2_plasticity_element(&fe_values, 0, &material, &plus, history)
            .expect("valid assembly")
            .residual;
        let r_minus = j2_plasticity_element(&fe_values, 0, &material, &minus, history)
            .expect("valid assembly")
            .residual;
        for i in 0..n_dofs {
            let finite_difference = (r_plus[i] - r_minus[i]) / (2.0 * h);
            let analytic = response.tangent[(i, j)];
            assert!(
                (finite_difference - analytic).abs() <= 1e-6 * (1.0 + analytic.abs()),
                "J2 tangent ({i},{j}): analytic {analytic}, finite difference {finite_difference}"
            );
        }
    }
}

#[test]
fn j2_algorithmic_tangent_matches_finite_differences() {
    check_j2_tangent_finite_differences(&distorted_quad(), &[]);
    check_j2_tangent_finite_differences(&distorted_hex(), &[]);

    // A second increment from a carried history: the tangent is taken with the
    // history of the increment frozen.
    let mapping = MappingQ1::<2>::new();
    let fe = FESystem::<2>::vector_q(1).expect("vector Q1");
    let quadrature = Quadrature::<2>::gauss_legendre(3).expect("Gauss rule");
    let fe_values = evaluate(&mapping, &fe, &quadrature, &distorted_quad());
    let material = J2Plasticity::<2>::new(2.5, 1.7, 0.05, 1.0).unwrap();
    let n_dofs = fe_values.dofs_per_cell();
    let dofs: Vec<f64> = (0..n_dofs)
        .map(|i| 0.1 * ((i as f64 + 1.0) * 0.5).cos())
        .collect();
    let first = j2_plasticity_element(&fe_values, 0, &material, &dofs, &[]).unwrap();
    check_j2_tangent_finite_differences(&distorted_quad(), &first.states);
}

fn check_j2_yield_condition<const DIM: usize>(cell: &CellGeometry<DIM>) {
    let mapping = MappingQ1::<DIM>::new();
    let fe = FESystem::<DIM>::vector_q(1).expect("vector Q1");
    let quadrature = Quadrature::<DIM>::gauss_legendre(2).expect("Gauss rule");
    let fe_values = evaluate(&mapping, &fe, &quadrature, cell);
    let n_dofs = fe_values.dofs_per_cell();
    let (yield_stress, hardening) = (0.05, 1.0);
    let material = J2Plasticity::<DIM>::new(2.5, 1.7, yield_stress, hardening).unwrap();

    let dofs: Vec<f64> = (0..n_dofs)
        .map(|i| 0.2 * ((i as f64 + 1.0) * 0.8).sin())
        .collect();
    let response = j2_plasticity_element(&fe_values, 0, &material, &dofs, &[]).unwrap();
    assert!(response.yielded.iter().any(|&yielded| yielded));

    for q in 0..fe_values.n_quadrature_points() {
        let state = response.states[q];
        if response.yielded[q] {
            assert!(state.equivalent_plastic_strain > 0.0);
            let value = material.yield_function(&response.stresses[q], &state);
            assert_close(value, 0.0, 1e-10, "yield condition after return mapping");
        } else {
            assert_eq!(state, J2State::zero(), "elastic points keep the state");
        }
    }

    // Carrying the history into a second increment accumulates plasticity.
    let second = j2_plasticity_element(&fe_values, 0, &material, &dofs, &response.states).unwrap();
    for q in 0..fe_values.n_quadrature_points() {
        assert!(
            second.states[q].equivalent_plastic_strain
                >= response.states[q].equivalent_plastic_strain,
            "equivalent plastic strain must not decrease"
        );
    }
    assert!(second.dissipated_energy >= 0.0);
}

#[test]
fn j2_plastic_loading_satisfies_the_yield_condition() {
    check_j2_yield_condition(&distorted_quad());
    check_j2_yield_condition(&distorted_hex());
}

#[test]
fn j2_rigid_body_motions_have_zero_residual() {
    // Small-strain models see the infinitesimal rotation (a skew gradient),
    // for which the symmetric gradient and hence the residual vanish.
    let material = J2Plasticity::<2>::new(2.5, 1.7, 0.5, 2.0).unwrap();
    let mapping = MappingQ1::<2>::new();
    let fe = FESystem::<2>::vector_q(1).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let fe_values = evaluate(&mapping, &fe, &quadrature, &distorted_quad());
    let spin = Tensor2::new([[0.0, -0.3], [0.3, 0.0]]);
    let dofs = linear_field_dofs(
        &fe,
        &mapping,
        &distorted_quad(),
        &spin,
        &Tensor1::new([0.2, -0.4]),
    );
    let response = j2_plasticity_element(&fe_values, 0, &material, &dofs, &[]).unwrap();
    for (i, &value) in response.residual.iter().enumerate() {
        assert!(
            value.abs() <= 1e-12,
            "rigid motion J2 residual entry {i} = {value}"
        );
    }
}

// ---------------------------------------------------------------------------
// Invalid inputs
// ---------------------------------------------------------------------------

#[test]
fn invalid_element_and_quadrature_combinations_return_errors() {
    // Embedded cells have no square Jacobian and therefore no physical
    // gradients: both kernels must reject them instead of panicking.
    let embedded_mapping = MappingQ1::<1, 2>::new();
    let embedded_fe = dealii_rust_v2::fe::FeQ::<1>::new(1).unwrap();
    let embedded_quadrature = Quadrature::<1>::gauss_legendre(2).unwrap();
    let embedded_cell = CellGeometry {
        cell_index: 0,
        vertex_ids: vec![0, 1],
        vertices: vec![Point([0.0, 0.0]), Point([1.0, 0.0])],
    };
    let mut embedded_values = FEValues::new(
        &embedded_mapping,
        &embedded_fe,
        &embedded_quadrature,
        UpdateFlags::JXW,
    )
    .unwrap();
    embedded_values.reinit(&embedded_cell).unwrap();
    let material = SaintVenantKirchhoff::<1>::new(2.5, 1.7).unwrap();
    assert!(
        hyperelastic_element(&embedded_values, 0, &material, &[0.0, 0.0]).is_err(),
        "hyperelastic kernel must reject embedded cells"
    );
    let j2 = J2Plasticity::<1>::new(2.5, 1.7, 0.5, 1.0).unwrap();
    assert!(
        j2_plasticity_element(&embedded_values, 0, &j2, &[0.0, 0.0], &[]).is_err(),
        "J2 kernel must reject embedded cells"
    );

    // A valid 2D element for the remaining checks.
    let mapping = MappingQ1::<2>::new();
    let fe = FESystem::<2>::vector_q(1).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let fe_values = evaluate(&mapping, &fe, &quadrature, &unit_square());
    let material = SaintVenantKirchhoff::<2>::new(2.5, 1.7).unwrap();
    let dofs = vec![0.0; fe_values.dofs_per_cell()];

    // Displacement component range out of bounds and overflowing.
    assert!(hyperelastic_element(&fe_values, 1, &material, &dofs).is_err());
    assert!(hyperelastic_element(&fe_values, usize::MAX, &material, &dofs).is_err());

    // Local vector length mismatch.
    assert!(hyperelastic_element(&fe_values, 0, &material, &dofs[1..]).is_err());

    // J2 history must be empty or one state per quadrature point.
    let j2 = J2Plasticity::<2>::new(2.5, 1.7, 0.5, 1.0).unwrap();
    assert!(j2_plasticity_element(&fe_values, 0, &j2, &dofs, &[J2State::zero()]).is_err());

    // Non-finite local values propagate as errors from the material.
    let mut broken = dofs.clone();
    broken[0] = f64::NAN;
    assert!(hyperelastic_element(&fe_values, 0, &material, &broken).is_err());
    assert!(j2_plasticity_element(&fe_values, 0, &j2, &broken, &[]).is_err());
}

#[test]
fn element_newton_rejects_invalid_dirichlet_conditions() {
    let options = NewtonOptions::<f64>::new(1e-12, 10).unwrap();
    let residual = |u: &Tensor1<2>| Ok(Tensor1::new([u.0[0], u.0[1]]));
    let tangent = |_: &Tensor1<2>| Ok(Tensor2::new([[1.0, 0.0], [0.0, 1.0]]));
    let initial = Tensor1::new([0.0, 0.0]);

    // Duplicate DoF.
    let duplicate = [
        DirichletCondition { dof: 0, value: 1.0 },
        DirichletCondition { dof: 0, value: 2.0 },
    ];
    assert!(
        dealii_rust_v2::physics::assembly::element_newton_solve(
            initial, &options, &duplicate, residual, tangent,
        )
        .is_err()
    );

    // Out-of-range DoF.
    let out_of_range = [DirichletCondition { dof: 2, value: 1.0 }];
    assert!(
        dealii_rust_v2::physics::assembly::element_newton_solve(
            initial,
            &options,
            &out_of_range,
            residual,
            tangent,
        )
        .is_err()
    );
}

#[test]
fn kernels_instantiate_with_f32() {
    let mapping = MappingQ1::<2, 2, f32>::new();
    let fe = FESystem::<2, f32>::vector_q(1).unwrap();
    let quadrature = Quadrature::<2, f32>::gauss_legendre(2).unwrap();
    let cell = CellGeometry::<2, 2, f32> {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2, 3],
        vertices: vec![
            Point([0.0, 0.0]),
            Point([1.0, 0.0]),
            Point([0.0, 1.0]),
            Point([1.0, 1.0]),
        ],
    };
    let mut fe_values = FEValues::<2, 2, f32>::new(
        &mapping,
        &fe,
        &quadrature,
        UpdateFlags::GRADIENTS | UpdateFlags::JXW,
    )
    .unwrap();
    fe_values.reinit(&cell).unwrap();
    let dofs: Vec<f32> = (0..fe_values.dofs_per_cell())
        .map(|i| 0.01 * i as f32)
        .collect();

    let material = SaintVenantKirchhoff::<2, f32>::new(2.5, 1.7).unwrap();
    let response = hyperelastic_element(&fe_values, 0, &material, &dofs).unwrap();
    assert!(response.residual.iter().all(|value| value.is_finite()));
    assert!(response.tangent.is_finite());

    let j2 = J2Plasticity::<2, f32>::new(2.5, 1.7, 0.05, 1.0).unwrap();
    let history = vec![J2State::<2, f32>::zero(); fe_values.n_quadrature_points()];
    let plastic = j2_plasticity_element(&fe_values, 0, &j2, &dofs, &history).unwrap();
    assert!(plastic.residual.iter().all(|value| value.is_finite()));
    assert!(plastic.tangent.is_finite());
    assert_eq!(plastic.states.len(), fe_values.n_quadrature_points());
}
