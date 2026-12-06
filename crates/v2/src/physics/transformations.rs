#![forbid(unsafe_code)]

//! Push-forward and pull-back transformations of second-order tensors.
//!
//! The module mirrors the functional scope of deal.II's
//! `Physics::Transformations` for rank-2 tensors: contravariant (stress-like),
//! covariant (strain-like) and Piola (volume-weighted) mappings, plus the basis
//! transformation `B T B^T` and Nanson's formula. All formulas are the
//! standard ones from Holzapfel (2000) and Wriggers (2008), reimplemented from
//! first principles under ADR-0002.
//!
//! Operations that need `F^-1` or `det F` return [`Result`] and reject
//! singular or non-finite deformation gradients; purely algebraic pushes
//! return the tensor directly.

use crate::Result;
use crate::base::{Scalar, SymmetricTensor2, Tensor1, Tensor2};
use crate::physics::kinematics::cofactor;

/// Basis transformation `B T B^T` of a rank-2 tensor.
pub fn basis_transformation<const DIM: usize, T: Scalar>(
    t: &Tensor2<DIM, T>,
    b: &Tensor2<DIM, T>,
) -> Tensor2<DIM, T> {
    b.matmul(t).matmul(&b.transpose())
}

/// Basis transformation `B T B^T` of a symmetric rank-2 tensor; the result is
/// symmetric and stored as such.
pub fn basis_transformation_symmetric<const DIM: usize, T: Scalar>(
    t: &SymmetricTensor2<DIM, T>,
    b: &Tensor2<DIM, T>,
) -> SymmetricTensor2<DIM, T> {
    basis_transformation(&t.as_tensor2(), b).symmetrize()
}

/// Nanson's formula `n da/dA = (cof F) N`, mapping a referential area normal
/// to the spatial area normal scaled by the area ratio.
///
/// Returns an error when `F` is singular or has non-finite entries.
pub fn nansons_formula<const DIM: usize, T: Scalar>(
    n: Tensor1<DIM, T>,
    f: &Tensor2<DIM, T>,
) -> Result<Tensor1<DIM, T>> {
    Ok(cofactor(f)?.matvec(n))
}

/// Contravariant transformations `chi(T) = F T F^T` (stress-like quantities
/// such as the Kirchhoff stress and, up to `1/J`, the Cauchy stress).
pub mod contravariant {
    use super::{basis_transformation, basis_transformation_symmetric};
    use crate::base::{Scalar, SymmetricTensor2, Tensor2};
    use crate::{Result, error};

    /// `F T F^T` for a rank-2 tensor.
    pub fn push_forward<const DIM: usize, T: Scalar>(
        t: &Tensor2<DIM, T>,
        f: &Tensor2<DIM, T>,
    ) -> Tensor2<DIM, T> {
        basis_transformation(t, f)
    }

    /// `F T F^T` for a symmetric rank-2 tensor.
    pub fn push_forward_symmetric<const DIM: usize, T: Scalar>(
        t: &SymmetricTensor2<DIM, T>,
        f: &Tensor2<DIM, T>,
    ) -> SymmetricTensor2<DIM, T> {
        basis_transformation_symmetric(t, f)
    }

    /// `F^-1 t F^-T` for a rank-2 tensor.
    ///
    /// Returns an error when `F` is singular or has non-finite entries.
    pub fn pull_back<const DIM: usize, T: Scalar>(
        t: &Tensor2<DIM, T>,
        f: &Tensor2<DIM, T>,
    ) -> Result<Tensor2<DIM, T>> {
        let inverse = f
            .inverse()
            .map_err(|_| error("cannot pull back with a singular deformation gradient"))?;
        Ok(basis_transformation(t, &inverse))
    }

    /// `F^-1 t F^-T` for a symmetric rank-2 tensor.
    ///
    /// Returns an error when `F` is singular or has non-finite entries.
    pub fn pull_back_symmetric<const DIM: usize, T: Scalar>(
        t: &SymmetricTensor2<DIM, T>,
        f: &Tensor2<DIM, T>,
    ) -> Result<SymmetricTensor2<DIM, T>> {
        let inverse = f
            .inverse()
            .map_err(|_| error("cannot pull back with a singular deformation gradient"))?;
        Ok(basis_transformation_symmetric(t, &inverse))
    }
}

/// Covariant transformations `chi(T) = F^-T T F^-1` (strain-like quantities
/// such as the Green-Lagrange strain pushed to Almansi form).
pub mod covariant {
    use super::{basis_transformation, basis_transformation_symmetric};
    use crate::base::{Scalar, SymmetricTensor2, Tensor2};
    use crate::{Result, error};

    /// `F^-T T F^-1` for a rank-2 tensor.
    ///
    /// Returns an error when `F` is singular or has non-finite entries.
    pub fn push_forward<const DIM: usize, T: Scalar>(
        t: &Tensor2<DIM, T>,
        f: &Tensor2<DIM, T>,
    ) -> Result<Tensor2<DIM, T>> {
        let inverse_transpose = f
            .inverse_transpose()
            .map_err(|_| error("cannot push forward with a singular deformation gradient"))?;
        Ok(basis_transformation(t, &inverse_transpose))
    }

    /// `F^-T T F^-1` for a symmetric rank-2 tensor.
    ///
    /// Returns an error when `F` is singular or has non-finite entries.
    pub fn push_forward_symmetric<const DIM: usize, T: Scalar>(
        t: &SymmetricTensor2<DIM, T>,
        f: &Tensor2<DIM, T>,
    ) -> Result<SymmetricTensor2<DIM, T>> {
        let inverse_transpose = f
            .inverse_transpose()
            .map_err(|_| error("cannot push forward with a singular deformation gradient"))?;
        Ok(basis_transformation_symmetric(t, &inverse_transpose))
    }

    /// `F^T t F` for a rank-2 tensor.
    pub fn pull_back<const DIM: usize, T: Scalar>(
        t: &Tensor2<DIM, T>,
        f: &Tensor2<DIM, T>,
    ) -> Tensor2<DIM, T> {
        basis_transformation(t, &f.transpose())
    }

    /// `F^T t F` for a symmetric rank-2 tensor.
    pub fn pull_back_symmetric<const DIM: usize, T: Scalar>(
        t: &SymmetricTensor2<DIM, T>,
        f: &Tensor2<DIM, T>,
    ) -> SymmetricTensor2<DIM, T> {
        basis_transformation_symmetric(t, &f.transpose())
    }
}

/// Piola transformations `J^-1 F T F^T` and their inverse `J F^-1 t F^-T`
/// (nominal-stress-like quantities weighted by the volume ratio).
pub mod piola {
    use super::contravariant;
    use crate::Result;
    use crate::base::{Scalar, SymmetricTensor2, Tensor2};
    use crate::physics::kinematics::jacobian;

    /// `J^-1 F T F^T` for a rank-2 tensor.
    ///
    /// Returns an error when `F` is singular, non-finite or has `J <= 0`.
    pub fn push_forward<const DIM: usize, T: Scalar>(
        t: &Tensor2<DIM, T>,
        f: &Tensor2<DIM, T>,
    ) -> Result<Tensor2<DIM, T>> {
        let j = jacobian(f)?;
        Ok(contravariant::push_forward(t, f).scale(T::one() / j))
    }

    /// `J^-1 F T F^T` for a symmetric rank-2 tensor.
    ///
    /// Returns an error when `F` is singular, non-finite or has `J <= 0`.
    pub fn push_forward_symmetric<const DIM: usize, T: Scalar>(
        t: &SymmetricTensor2<DIM, T>,
        f: &Tensor2<DIM, T>,
    ) -> Result<SymmetricTensor2<DIM, T>> {
        let j = jacobian(f)?;
        Ok(contravariant::push_forward_symmetric(t, f).scale(T::one() / j))
    }

    /// `J F^-1 t F^-T` for a rank-2 tensor.
    ///
    /// Returns an error when `F` is singular, non-finite or has `J <= 0`.
    pub fn pull_back<const DIM: usize, T: Scalar>(
        t: &Tensor2<DIM, T>,
        f: &Tensor2<DIM, T>,
    ) -> Result<Tensor2<DIM, T>> {
        let j = jacobian(f)?;
        Ok(contravariant::pull_back(t, f)?.scale(j))
    }

    /// `J F^-1 t F^-T` for a symmetric rank-2 tensor.
    ///
    /// Returns an error when `F` is singular, non-finite or has `J <= 0`.
    pub fn pull_back_symmetric<const DIM: usize, T: Scalar>(
        t: &SymmetricTensor2<DIM, T>,
        f: &Tensor2<DIM, T>,
    ) -> Result<SymmetricTensor2<DIM, T>> {
        let j = jacobian(f)?;
        Ok(contravariant::pull_back_symmetric(t, f)?.scale(j))
    }
}
