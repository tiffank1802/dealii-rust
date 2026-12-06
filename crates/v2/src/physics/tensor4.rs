#![forbid(unsafe_code)]

//! Rank-4 tensors backing the constitutive tangents of `v2::physics`.
//!
//! The base tensor module stops at rank 2, so the fourth-order tensors needed
//! by elasticity (the consistent tangent `C_{ijkl} = d sigma_{ij} / d
//! epsilon_{kl}` and the geometric tangent `A_{iJkL} = d P_{iJ} / d F_{kL}`)
//! are provided here. They are plain stack-allocated arrays, implemented from
//! first principles under ADR-0002.

use crate::base::{Scalar, SymmetricTensor2, Tensor2};

/// Rank-4 tensor in `DIM`-dimensional space, stored row-major as
/// `data[i][j][k][l]`.
///
/// The first index pair `(i, j)` belongs to the rank-2 tensor that results
/// from a double contraction and the second pair `(k, l)` to the tensor being
/// contracted, i.e. `(A : B)_{ij} = sum_{k,l} A_{ijkl} B_{kl}`.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Tensor4<const DIM: usize, T = f64>(pub [[[[T; DIM]; DIM]; DIM]; DIM]);

impl<const DIM: usize, T: Scalar> Default for Tensor4<DIM, T> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<const DIM: usize, T: Scalar> Tensor4<DIM, T> {
    /// Zero rank-4 tensor.
    pub fn zero() -> Self {
        Self([[[[T::zero(); DIM]; DIM]; DIM]; DIM])
    }

    /// Construct from raw row-major components.
    pub const fn new(data: [[[[T; DIM]; DIM]; DIM]; DIM]) -> Self {
        Self(data)
    }

    /// Rank-4 identity `I_{ijkl} = delta_{ik} delta_{jl}`, which maps every
    /// rank-2 tensor to itself.
    pub fn identity() -> Self {
        let mut data = [[[[T::zero(); DIM]; DIM]; DIM]; DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                data[i][j][i][j] = T::one();
            }
        }
        Self(data)
    }

    /// Fourth-order symmetric identity
    /// `S_{ijkl} = 0.5 (delta_{ik} delta_{jl} + delta_{il} delta_{jk})`, which
    /// symmetrizes a general rank-2 tensor and leaves a symmetric one
    /// unchanged.
    pub fn symmetric_identity() -> Self {
        let mut data = [[[[T::zero(); DIM]; DIM]; DIM]; DIM];
        let half = T::from_f64(0.5);
        for i in 0..DIM {
            for j in 0..DIM {
                data[i][j][i][j] += half;
                data[i][j][j][i] += half;
            }
        }
        Self(data)
    }

    /// Outer product `(a otimes b)_{ijkl} = a_{ij} b_{kl}`.
    pub fn outer_product(a: &Tensor2<DIM, T>, b: &Tensor2<DIM, T>) -> Self {
        let mut data = [[[[T::zero(); DIM]; DIM]; DIM]; DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                for k in 0..DIM {
                    for l in 0..DIM {
                        data[i][j][k][l] = a.0[i][j] * b.0[k][l];
                    }
                }
            }
        }
        Self(data)
    }

    /// Elementwise sum `A + B`.
    pub fn add(&self, other: &Self) -> Self {
        let mut data = [[[[T::zero(); DIM]; DIM]; DIM]; DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                for k in 0..DIM {
                    for l in 0..DIM {
                        data[i][j][k][l] = self.0[i][j][k][l] + other.0[i][j][k][l];
                    }
                }
            }
        }
        Self(data)
    }

    /// Scalar multiplication `s A`.
    pub fn scale(&self, s: T) -> Self {
        let mut data = [[[[T::zero(); DIM]; DIM]; DIM]; DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                for k in 0..DIM {
                    for l in 0..DIM {
                        data[i][j][k][l] = self.0[i][j][k][l] * s;
                    }
                }
            }
        }
        Self(data)
    }

    /// Double contraction with a rank-2 tensor:
    /// `(A : B)_{ij} = sum_{k,l} A_{ijkl} B_{kl}`.
    pub fn double_contract(&self, b: &Tensor2<DIM, T>) -> Tensor2<DIM, T> {
        let mut data = [[T::zero(); DIM]; DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                let mut sum = T::zero();
                for k in 0..DIM {
                    for l in 0..DIM {
                        sum += self.0[i][j][k][l] * b.0[k][l];
                    }
                }
                data[i][j] = sum;
            }
        }
        Tensor2(data)
    }

    /// Double contraction with a symmetric rank-2 tensor; the storage is dense
    /// so this is the same sum as [`Self::double_contract`] with a typed input.
    pub fn double_contract_symmetric(&self, b: &SymmetricTensor2<DIM, T>) -> Tensor2<DIM, T> {
        self.double_contract(&b.as_tensor2())
    }

    /// Major transpose `A^T_{ijkl} = A_{klij}`.
    pub fn major_transpose(&self) -> Self {
        let mut data = [[[[T::zero(); DIM]; DIM]; DIM]; DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                for k in 0..DIM {
                    for l in 0..DIM {
                        data[i][j][k][l] = self.0[k][l][i][j];
                    }
                }
            }
        }
        Self(data)
    }
}
