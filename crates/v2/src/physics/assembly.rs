#![forbid(unsafe_code)]

//! Element-level assembly kernels for nonlinear solid mechanics.
//!
//! The kernels integrate residual vectors and tangent matrices of a
//! displacement block over the quadrature points of an already reinitialized
//! [`FEValues`] object in the total Lagrangian formulation: the input is the
//! local displacement DoF vector and every material point is described by the
//! deformation gradient `F = I + grad u` with the gradient taken with respect
//! to the reference coordinates.
//!
//! - [`hyperelastic_element`] assembles the internal force and the material
//!   tangent of a hyperelastic material ([`HyperelasticMaterial`]).
//! - [`j2_plasticity_element`] assembles the residual and the consistent
//!   algorithmic tangent of small-strain J2 elastoplasticity, carrying the
//!   history state in and out per quadrature point.
//! - [`element_newton_solve`] is the element-level Newton driver on top of
//!   [`newton_solve_traced`](crate::physics::newton::newton_solve_traced), with
//!   local Dirichlet conditions, and [`hyperelastic_element_newton`] binds it
//!   to a hyperelastic element.
//!
//! Residuals and tangents are indexed by local DoF (one scalar entry per local
//! DoF), so mixed elements can be handled by selecting the displacement block
//! with `displacement_component`: DoFs outside that block contribute a zero
//! row and column. The tangent of a hyperelastic or associative elastoplastic
//! material is symmetric, so only its upper triangle is integrated and the
//! lower triangle is mirrored bit for bit.

use crate::base::{Scalar, SymmetricTensor2, Tensor1, Tensor2};
use crate::fe_values::FEValues;
use crate::integrators::LocalMatrix;
use crate::physics::kinematics::deformation_gradient;
use crate::physics::materials::{HyperelasticMaterial, J2Plasticity, J2State};
use crate::physics::newton::{NewtonOptions, NewtonTrace, newton_solve_traced};
use crate::{Result, error};

/// Euclidean norm of a residual slice.
fn residual_norm<T: Scalar>(residual: &[T]) -> T {
    let mut sum = T::zero();
    for &value in residual {
        sum += value * value;
    }
    sum.sqrt()
}

/// Copy a residual slice into a fixed-size vector, requiring `N` entries.
fn residual_tensor<const N: usize, T: Scalar>(residual: &[T]) -> Result<Tensor1<N, T>> {
    let data: [T; N] = residual
        .try_into()
        .map_err(|_| error("element residual length does not match N"))?;
    Ok(Tensor1::new(data))
}

/// Copy a tangent matrix into a fixed-size matrix, requiring an `N x N` matrix.
fn tangent_tensor<const N: usize, T: Scalar>(tangent: &LocalMatrix<T>) -> Result<Tensor2<N, T>> {
    if tangent.rows() != N || tangent.cols() != N {
        return Err(error("element tangent dimensions do not match N"));
    }
    let mut data = [[T::zero(); N]; N];
    for (i, row) in data.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            *entry = tangent[(i, j)];
        }
    }
    Ok(Tensor2::new(data))
}

/// Residual vector and tangent matrix of one element.
///
/// The residual has one entry per local DoF and the tangent is a dense
/// `n_dofs x n_dofs` [`LocalMatrix`] ready to be scattered into the global
/// system.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementResponse<T = f64> {
    /// Internal-force residual, one entry per local DoF.
    pub residual: Vec<T>,
    /// Tangent matrix `d residual / d local DoF`.
    pub tangent: LocalMatrix<T>,
}

impl<T: Scalar> ElementResponse<T> {
    /// Euclidean norm of the residual.
    pub fn residual_norm(&self) -> T {
        residual_norm(&self.residual)
    }

    /// Copy the residual into a fixed-size vector, requiring `N` entries.
    pub fn residual_tensor<const N: usize>(&self) -> Result<Tensor1<N, T>> {
        residual_tensor(&self.residual)
    }

    /// Copy the tangent into a fixed-size matrix, requiring an `N x N` tangent.
    pub fn tangent_tensor<const N: usize>(&self) -> Result<Tensor2<N, T>> {
        tangent_tensor(&self.tangent)
    }
}

/// Element response of the J2 plasticity kernel with carried history.
#[derive(Debug, Clone, PartialEq)]
pub struct J2ElementResponse<const DIM: usize, T = f64> {
    /// Internal-force residual, one entry per local DoF.
    pub residual: Vec<T>,
    /// Consistent algorithmic tangent `d residual / d local DoF`.
    pub tangent: LocalMatrix<T>,
    /// Stress at every quadrature point after the return mapping.
    pub stresses: Vec<SymmetricTensor2<DIM, T>>,
    /// Updated history state at every quadrature point.
    pub states: Vec<J2State<DIM, T>>,
    /// Whether the return mapping was plastic at every quadrature point.
    pub yielded: Vec<bool>,
    /// Integrated incremental plastic dissipation `sum_q w_q * dissipation_q`.
    pub dissipated_energy: T,
}

impl<const DIM: usize, T: Scalar> J2ElementResponse<DIM, T> {
    /// Euclidean norm of the residual.
    pub fn residual_norm(&self) -> T {
        residual_norm(&self.residual)
    }

    /// Copy the residual into a fixed-size vector, requiring `N` entries.
    pub fn residual_tensor<const N: usize>(&self) -> Result<Tensor1<N, T>> {
        residual_tensor(&self.residual)
    }

    /// Copy the tangent into a fixed-size matrix, requiring an `N x N` tangent.
    pub fn tangent_tensor<const N: usize>(&self) -> Result<Tensor2<N, T>> {
        tangent_tensor(&self.tangent)
    }
}

/// Validate the displacement block and the local DoF vector of a kernel.
fn validate_block<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
    fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
    displacement_component: usize,
    local_displacement: &[T],
) -> Result<()> {
    if SPACEDIM != DIM {
        return Err(error(
            "element assembly requires SPACEDIM == DIM for physical gradients",
        ));
    }
    if local_displacement.len() != fe_values.dofs_per_cell() {
        return Err(error(
            "local displacement length must equal FEValues::dofs_per_cell",
        ));
    }
    let component_end = displacement_component
        .checked_add(DIM)
        .ok_or_else(|| error("displacement component range overflow"))?;
    if component_end > fe_values.n_components() {
        return Err(error("displacement component range out of bounds"));
    }
    Ok(())
}

/// Assemble the internal force and the material tangent of a hyperelastic
/// material on the displacement block `displacement_component..+DIM`.
///
/// `local_displacement` holds one scalar coefficient per local DoF (the same
/// ordering as [`FEValues`]); the displacement gradient at quadrature point
/// `q` is `grad u = sum_i u_i grad phi_i` restricted to the selected block.
/// The deformation gradient is `F = I + grad u`, the residual is
/// `R_i = integral P : grad phi_i dx` with `P = dW/dF`, and the tangent is
/// `K_ij = integral grad phi_i : A : grad phi_j dx` with `A = dP/dF`.
///
/// Requires [`UpdateFlags::GRADIENTS`](crate::fe_values::UpdateFlags::GRADIENTS)
/// and [`UpdateFlags::JXW`](crate::fe_values::UpdateFlags::JXW), and
/// `SPACEDIM == DIM`. Returns an error for an embedded cell, a displacement
/// block outside the element's components, a local vector whose length does
/// not match the DoF count, or a non-admissible deformation gradient
/// (`J <= 0` or non-finite entries).
pub fn hyperelastic_element<const DIM: usize, const SPACEDIM: usize, T: Scalar, M>(
    fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
    displacement_component: usize,
    material: &M,
    local_displacement: &[T],
) -> Result<ElementResponse<T>>
where
    M: HyperelasticMaterial<DIM, T>,
{
    validate_block(fe_values, displacement_component, local_displacement)?;

    let n_dofs = fe_values.dofs_per_cell();
    let vector = fe_values.vector(displacement_component);
    let mut residual = vec![T::zero(); n_dofs];
    let mut tangent = LocalMatrix::zero(n_dofs, n_dofs);
    let mut gradients = vec![Tensor2::<DIM, T>::zero(); n_dofs];
    for q in 0..fe_values.n_quadrature_points() {
        let weight = fe_values.jxw(q);
        let mut displacement_gradient = Tensor2::<DIM, T>::zero();
        for (i, gradient) in gradients.iter_mut().enumerate() {
            *gradient = vector.gradient(i, q);
            displacement_gradient =
                displacement_gradient.add(&gradient.scale(local_displacement[i]));
        }
        let deformation = deformation_gradient(&displacement_gradient);
        let (pk1, material_tangent) = material.pk1_stress_and_tangent(&deformation)?;
        for i in 0..n_dofs {
            residual[i] += weight * pk1.double_contract(&gradients[i]);
            for j in 0..=i {
                let contracted = material_tangent.double_contract(&gradients[j]);
                let value = weight * contracted.double_contract(&gradients[i]);
                tangent[(i, j)] += value;
                if i != j {
                    tangent[(j, i)] += value;
                }
            }
        }
    }
    Ok(ElementResponse { residual, tangent })
}

/// Assemble the residual and the consistent algorithmic tangent of
/// small-strain J2 elastoplasticity on the displacement block
/// `displacement_component..+DIM`.
///
/// The strain at quadrature point `q` is `epsilon = sum_i u_i sym(grad phi_i)`
/// restricted to the selected block. The return mapping of `material` is
/// applied with the history state at the beginning of the increment, producing
/// `sigma`, the algorithmic tangent `C_ep` and the updated state. The residual
/// is `R_i = integral sigma : sym(grad phi_i) dx`, the tangent is
/// `K_ij = integral sym(grad phi_i) : C_ep : sym(grad phi_j) dx`, and the
/// updated states, stresses, yield flags and integrated dissipation are
/// returned alongside.
///
/// `history` must be empty (virgin material at every point) or hold exactly
/// one [`J2State`] per quadrature point. Requires
/// [`UpdateFlags::GRADIENTS`](crate::fe_values::UpdateFlags::GRADIENTS) and
/// [`UpdateFlags::JXW`](crate::fe_values::UpdateFlags::JXW), and
/// `SPACEDIM == DIM`; invalid blocks, vectors, histories, non-finite strains or
/// invalid states are reported as errors.
pub fn j2_plasticity_element<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
    fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
    displacement_component: usize,
    material: &J2Plasticity<DIM, T>,
    local_displacement: &[T],
    history: &[J2State<DIM, T>],
) -> Result<J2ElementResponse<DIM, T>> {
    validate_block(fe_values, displacement_component, local_displacement)?;
    let n_q_points = fe_values.n_quadrature_points();
    if !history.is_empty() && history.len() != n_q_points {
        return Err(error(
            "history must be empty or have one state per quadrature point",
        ));
    }
    let n_dofs = fe_values.dofs_per_cell();
    let vector = fe_values.vector(displacement_component);
    let mut residual = vec![T::zero(); n_dofs];
    let mut tangent = LocalMatrix::zero(n_dofs, n_dofs);
    let mut stresses = Vec::with_capacity(n_q_points);
    let mut states = Vec::with_capacity(n_q_points);
    let mut yielded = Vec::with_capacity(n_q_points);
    let mut dissipated_energy = T::zero();
    let mut symmetric_gradients = vec![SymmetricTensor2::<DIM, T>::zero(); n_dofs];
    for q in 0..n_q_points {
        let weight = fe_values.jxw(q);
        let mut strain = SymmetricTensor2::<DIM, T>::zero();
        for (i, gradient) in symmetric_gradients.iter_mut().enumerate() {
            *gradient = vector.symmetric_gradient(i, q);
            strain = strain.add(&gradient.scale(local_displacement[i]));
        }
        let state = if history.is_empty() {
            J2State::zero()
        } else {
            history[q]
        };
        let response = material.return_mapping(&strain, &state)?;
        for i in 0..n_dofs {
            residual[i] += weight * response.stress.double_contract(&symmetric_gradients[i]);
            for j in 0..=i {
                let contracted = response
                    .tangent
                    .double_contract_symmetric(&symmetric_gradients[j]);
                let value =
                    weight * contracted.double_contract(&symmetric_gradients[i].as_tensor2());
                tangent[(i, j)] += value;
                if i != j {
                    tangent[(j, i)] += value;
                }
            }
        }
        stresses.push(response.stress);
        states.push(response.state);
        yielded.push(response.yielded);
        dissipated_energy += weight * response.dissipated_energy;
    }
    Ok(J2ElementResponse {
        residual,
        tangent,
        stresses,
        states,
        yielded,
        dissipated_energy,
    })
}

/// A local Dirichlet condition: local DoF `dof` is held at `value` during an
/// element Newton solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirichletCondition<T = f64> {
    /// Local DoF index.
    pub dof: usize,
    /// Prescribed value of that DoF.
    pub value: T,
}

/// Element-level Newton driver for `residual(u) = 0` with local Dirichlet
/// conditions.
///
/// The constrained DoFs replace their residual row by `u_dof - value` and
/// their tangent row by the identity, while the coupling column is kept, so
/// each Newton step is the exact linearization of the constrained system:
/// the constrained increments become `value - u_dof` and the free increments
/// solve the reduced system with the corresponding right-hand side. The solve
/// itself is
/// [`newton_solve_traced`](crate::physics::newton::newton_solve_traced), which
/// reuses the residual/tangent convention of
/// [`newton_solve`](crate::physics::newton::newton_solve) and reports the
/// residual norm at every iterate.
///
/// Pure displacement element tangents are singular until the rigid-body modes
/// are removed, so a caller solving a free element must constrain enough DoFs
/// (three in 2D, six in 3D). Returns an error for a duplicate or out-of-range
/// constrained DoF, or when Newton does not converge.
pub fn element_newton_solve<const N: usize, T: Scalar>(
    initial: Tensor1<N, T>,
    options: &NewtonOptions<T>,
    dirichlet: &[DirichletCondition<T>],
    residual: impl Fn(&Tensor1<N, T>) -> Result<Tensor1<N, T>>,
    tangent: impl Fn(&Tensor1<N, T>) -> Result<Tensor2<N, T>>,
) -> Result<NewtonTrace<N, T>> {
    for (index, condition) in dirichlet.iter().enumerate() {
        if condition.dof >= N {
            return Err(error("Dirichlet condition DoF out of bounds"));
        }
        if dirichlet[..index]
            .iter()
            .any(|previous| previous.dof == condition.dof)
        {
            return Err(error("duplicate Dirichlet condition"));
        }
    }
    let constrained_residual = |u: &Tensor1<N, T>| {
        let mut value = residual(u)?;
        for condition in dirichlet {
            value.0[condition.dof] = u.0[condition.dof] - condition.value;
        }
        Ok(value)
    };
    let constrained_tangent = |u: &Tensor1<N, T>| {
        let mut matrix = tangent(u)?;
        for condition in dirichlet {
            for j in 0..N {
                matrix.0[condition.dof][j] = T::zero();
            }
            matrix.0[condition.dof][condition.dof] = T::one();
        }
        Ok(matrix)
    };
    newton_solve_traced(initial, options, constrained_residual, constrained_tangent)
}

/// Element-level Newton solve of a hyperelastic element with local Dirichlet
/// conditions.
///
/// `N` is inferred from `initial` and must equal `FEValues::dofs_per_cell`.
/// See [`element_newton_solve`] for the constraint handling and the
/// convergence report.
pub fn hyperelastic_element_newton<const DIM: usize, const SPACEDIM: usize, const N: usize, T, M>(
    fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
    displacement_component: usize,
    material: &M,
    options: &NewtonOptions<T>,
    initial: Tensor1<N, T>,
    dirichlet: &[DirichletCondition<T>],
) -> Result<NewtonTrace<N, T>>
where
    T: Scalar,
    M: HyperelasticMaterial<DIM, T>,
{
    if N != fe_values.dofs_per_cell() {
        return Err(error("N must equal FEValues::dofs_per_cell"));
    }
    element_newton_solve(
        initial,
        options,
        dirichlet,
        |u| {
            hyperelastic_element(fe_values, displacement_component, material, &u.0)?
                .residual_tensor()
        },
        |u| {
            hyperelastic_element(fe_values, displacement_component, material, &u.0)?
                .tangent_tensor()
        },
    )
}
