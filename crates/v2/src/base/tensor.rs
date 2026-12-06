#![forbid(unsafe_code)]

use crate::base::Scalar;
use crate::{Result, error};
use std::ops::{Add, Mul, Neg, Sub};

/// Compute the trace of a `DIM x DIM` row-major array.
fn matrix_trace<T: Scalar, const DIM: usize>(m: &[[T; DIM]; DIM]) -> T {
    let mut sum = T::zero();
    for (i, row) in m.iter().enumerate() {
        sum += row[i];
    }
    sum
}

/// Compute the Frobenius inner product `sum_{i,j} A_{ij} B_{ij}`.
fn matrix_double_contract<T: Scalar, const DIM: usize>(
    a: &[[T; DIM]; DIM],
    b: &[[T; DIM]; DIM],
) -> T {
    let mut sum = T::zero();
    for i in 0..DIM {
        for j in 0..DIM {
            sum += a[i][j] * b[i][j];
        }
    }
    sum
}

/// Elementwise sum of two `DIM x DIM` row-major arrays.
fn matrix_add<T: Scalar, const DIM: usize>(
    a: &[[T; DIM]; DIM],
    b: &[[T; DIM]; DIM],
) -> [[T; DIM]; DIM] {
    let mut out = [[T::zero(); DIM]; DIM];
    for i in 0..DIM {
        for j in 0..DIM {
            out[i][j] = a[i][j] + b[i][j];
        }
    }
    out
}

/// Scalar multiple of a `DIM x DIM` row-major array.
fn matrix_scale<T: Scalar, const DIM: usize>(a: &[[T; DIM]; DIM], s: T) -> [[T; DIM]; DIM] {
    let mut out = [[T::zero(); DIM]; DIM];
    for i in 0..DIM {
        for j in 0..DIM {
            out[i][j] = a[i][j] * s;
        }
    }
    out
}

/// `DIM x DIM` identity array.
fn matrix_identity<T: Scalar, const DIM: usize>() -> [[T; DIM]; DIM] {
    let mut out = [[T::zero(); DIM]; DIM];
    for i in 0..DIM {
        out[i][i] = T::one();
    }
    out
}

/// LU factorization with partial pivoting for dimensions that have no closed-form
/// inverse. `L` has an implicit unit diagonal in `lu`; `U` occupies its upper triangle.
/// `permutation[row]` is the original row now at `row` (`P A = L U`). Pivots are
/// compared against a tolerance relative to the largest input entry so that
/// uniformly scaled matrices behave identically.
fn lu_decompose<T: Scalar, const DIM: usize>(
    a: &[[T; DIM]; DIM],
) -> Result<([[T; DIM]; DIM], [usize; DIM], bool)> {
    let mut lu = *a;
    let mut permutation = [0usize; DIM];
    for (i, slot) in permutation.iter_mut().enumerate() {
        *slot = i;
    }
    let mut scale = T::zero();
    for row in a {
        for &value in row {
            if !T::is_finite(value) {
                return Err(error("Tensor2 LU input must have finite entries"));
            }
            let magnitude = value.abs();
            if magnitude > scale {
                scale = magnitude;
            }
        }
    }
    let tolerance = T::epsilon() * T::from_f64(8.0 * DIM as f64) * scale;
    let mut odd_permutation = false;
    for k in 0..DIM {
        let mut pivot_row = k;
        let mut pivot_magnitude = lu[k][k].abs();
        for row in (k + 1)..DIM {
            let magnitude = lu[row][k].abs();
            if magnitude > pivot_magnitude {
                pivot_magnitude = magnitude;
                pivot_row = row;
            }
        }
        if !T::is_finite(pivot_magnitude) || pivot_magnitude <= tolerance {
            return Err(error("cannot invert singular or ill-conditioned Tensor2"));
        }
        if pivot_row != k {
            lu.as_mut_slice().swap(k, pivot_row);
            permutation.swap(k, pivot_row);
            odd_permutation = !odd_permutation;
        }
        let pivot = lu[k][k];
        for row in (k + 1)..DIM {
            let factor = lu[row][k] / pivot;
            lu[row][k] = factor;
            for col in (k + 1)..DIM {
                lu[row][col] = lu[row][col] - factor * lu[k][col];
            }
        }
    }
    Ok((lu, permutation, odd_permutation))
}

/// Determinant from the LU factors; singular and non-finite inputs have no
/// meaningful determinant and yield zero.
fn lu_determinant<T: Scalar, const DIM: usize>(a: &[[T; DIM]; DIM]) -> T {
    let Ok((lu, _, odd_permutation)) = lu_decompose::<T, DIM>(a) else {
        return T::zero();
    };
    let mut det = if odd_permutation { -T::one() } else { T::one() };
    for k in 0..DIM {
        det *= lu[k][k];
    }
    det
}

/// Inverse from the LU factors, solving against each column of the identity.
fn lu_inverse<T: Scalar, const DIM: usize>(a: &[[T; DIM]; DIM]) -> Result<[[T; DIM]; DIM]> {
    let (lu, permutation, _) = lu_decompose::<T, DIM>(a)?;
    let mut out = [[T::zero(); DIM]; DIM];
    for col in 0..DIM {
        let mut intermediate = [T::zero(); DIM];
        for row in 0..DIM {
            // Solve `L y = P e_col`, not `L y = e_col`: the row swaps made
            // during factorization must also be applied to the right-hand side.
            let mut value = if permutation[row] == col {
                T::one()
            } else {
                T::zero()
            };
            for k in 0..row {
                value -= lu[row][k] * intermediate[k];
            }
            intermediate[row] = value;
        }
        let mut solution = [T::zero(); DIM];
        for row in (0..DIM).rev() {
            let mut value = intermediate[row];
            for k in (row + 1)..DIM {
                value -= lu[row][k] * solution[k];
            }
            solution[row] = value / lu[row][row];
        }
        for row in 0..DIM {
            out[row][col] = solution[row];
        }
    }
    if out.iter().flatten().any(|v| !T::is_finite(*v)) {
        return Err(error("Tensor2 inverse produced non-finite entry"));
    }
    Ok(out)
}

/// Rank-1 tensor (vector) in `DIM`-dimensional space with scalar `T`.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Tensor1<const DIM: usize, T = f64>(pub [T; DIM]);

impl<const DIM: usize, T: Scalar> Default for Tensor1<DIM, T> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<const DIM: usize, T: Scalar> Tensor1<DIM, T> {
    /// Zero vector.
    pub fn zero() -> Self {
        Self([T::zero(); DIM])
    }

    /// Construct from raw components.
    pub const fn new(v: [T; DIM]) -> Self {
        Self(v)
    }

    /// Euclidean dot product.
    pub fn dot(&self, other: Self) -> T {
        let mut sum = T::zero();
        for i in 0..DIM {
            sum += self.0[i] * other.0[i];
        }
        sum
    }

    /// Squared Euclidean norm.
    pub fn norm_sq(&self) -> T {
        self.dot(*self)
    }

    /// Euclidean norm.
    pub fn norm(&self) -> T {
        self.norm_sq().sqrt()
    }

    /// Componentwise vector sum.
    pub fn add(&self, other: Self) -> Self {
        let mut out = [T::zero(); DIM];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.0[i] + other.0[i];
        }
        Self(out)
    }

    /// Componentwise vector difference.
    pub fn sub(&self, other: Self) -> Self {
        let mut out = [T::zero(); DIM];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.0[i] - other.0[i];
        }
        Self(out)
    }

    /// Scalar multiplication.
    pub fn scale(&self, s: T) -> Self {
        let mut out = [T::zero(); DIM];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.0[i] * s;
        }
        Self(out)
    }

    /// Outer product `(self \otimes other)_{ij} = self_i * other_j`.
    pub fn outer_product(&self, other: Self) -> Tensor2<DIM, T> {
        let mut data = [[T::zero(); DIM]; DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                data[i][j] = self.0[i] * other.0[j];
            }
        }
        Tensor2(data)
    }
}

impl<const DIM: usize, T: Scalar> Add for Tensor1<DIM, T> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Tensor1::add(&self, rhs)
    }
}

impl<const DIM: usize, T: Scalar> Sub for Tensor1<DIM, T> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Tensor1::sub(&self, rhs)
    }
}

impl<const DIM: usize, T: Scalar> Mul<T> for Tensor1<DIM, T> {
    type Output = Self;

    fn mul(self, rhs: T) -> Self {
        self.scale(rhs)
    }
}

// A blanket `impl<...> Mul<Tensor1<DIM, T>> for T` violates the orphan rule:
// `T` is an uncovered type parameter appearing before the first local type.
// Concrete scalars keep the convenient `s * v` spelling for both supported types.
macro_rules! impl_scalar_mul_tensor1 {
    ($scalar:ty) => {
        impl<const DIM: usize> Mul<Tensor1<DIM, $scalar>> for $scalar {
            type Output = Tensor1<DIM, $scalar>;

            fn mul(self, rhs: Tensor1<DIM, $scalar>) -> Self::Output {
                rhs.scale(self)
            }
        }
    };
}

impl_scalar_mul_tensor1!(f64);
impl_scalar_mul_tensor1!(f32);

impl<const DIM: usize, T: Scalar> Neg for Tensor1<DIM, T> {
    type Output = Self;

    fn neg(self) -> Self {
        let mut out = [T::zero(); DIM];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = -self.0[i];
        }
        Self(out)
    }
}

/// Rectangular rank-2 tensor with `ROWS` rows and `COLS` columns, stored row-major
/// as `data[row][col]`. Used for Jacobians of cells embedded in a larger space.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct TensorRect<const ROWS: usize, const COLS: usize, T = f64>(pub [[T; COLS]; ROWS]);

impl<const ROWS: usize, const COLS: usize, T: Scalar> Default for TensorRect<ROWS, COLS, T> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<const ROWS: usize, const COLS: usize, T: Scalar> TensorRect<ROWS, COLS, T> {
    /// Zero rectangular tensor.
    pub fn zero() -> Self {
        Self([[T::zero(); COLS]; ROWS])
    }

    /// Construct from raw row-major components.
    pub const fn new(data: [[T; COLS]; ROWS]) -> Self {
        Self(data)
    }

    /// Matrix transpose, swapping the row and column counts.
    pub fn transpose(&self) -> TensorRect<COLS, ROWS, T> {
        let mut data = [[T::zero(); ROWS]; COLS];
        for row in 0..ROWS {
            for col in 0..COLS {
                data[col][row] = self.0[row][col];
            }
        }
        TensorRect(data)
    }

    /// Gram matrix `A^T A`, the metric used for `JxW` on embedded surfaces.
    pub fn gram(&self) -> Tensor2<COLS, T> {
        let mut data = [[T::zero(); COLS]; COLS];
        for i in 0..COLS {
            for j in 0..COLS {
                let mut sum = T::zero();
                for row in 0..ROWS {
                    sum += self.0[row][i] * self.0[row][j];
                }
                data[i][j] = sum;
            }
        }
        Tensor2(data)
    }

    /// Convert to a square [`Tensor2<N>`](Tensor2), returning `None` unless
    /// `ROWS == COLS == N`. Callers with a known row count can use [`Self::to_square`].
    pub fn to_square_as<const N: usize>(&self) -> Option<Tensor2<N, T>> {
        if ROWS != N || COLS != N {
            return None;
        }
        let mut data = [[T::zero(); N]; N];
        for row in 0..ROWS {
            for col in 0..COLS {
                data[row][col] = self.0[row][col];
            }
        }
        Some(Tensor2(data))
    }

    /// Convert to a square [`Tensor2`] with side `ROWS`, returning `None` when
    /// `ROWS != COLS`.
    pub fn to_square(&self) -> Option<Tensor2<ROWS, T>> {
        self.to_square_as::<ROWS>()
    }
}

/// Rank-2 tensor in `DIM`-dimensional space, stored row-major as `data[row][col]`.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Tensor2<const DIM: usize, T = f64>(pub [[T; DIM]; DIM]);

impl<const DIM: usize, T: Scalar> Default for Tensor2<DIM, T> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<const DIM: usize, T: Scalar> Tensor2<DIM, T> {
    /// Zero rank-2 tensor.
    pub fn zero() -> Self {
        Self([[T::zero(); DIM]; DIM])
    }

    /// Construct from raw row-major components.
    pub const fn new(data: [[T; DIM]; DIM]) -> Self {
        Self(data)
    }

    /// Identity rank-2 tensor.
    pub fn identity() -> Self {
        Self(matrix_identity())
    }

    /// Assemble a tensor whose column `j` is `cols[j]`.
    pub fn from_columns(cols: [Tensor1<DIM, T>; DIM]) -> Self {
        let mut data = [[T::zero(); DIM]; DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                data[i][j] = cols[j].0[i];
            }
        }
        Self(data)
    }

    /// Matrix transpose.
    pub fn transpose(&self) -> Self {
        let mut data = [[T::zero(); DIM]; DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                data[i][j] = self.0[j][i];
            }
        }
        Self(data)
    }

    /// Matrix trace `sum_i A_{ii}`.
    pub fn trace(&self) -> T {
        matrix_trace(&self.0)
    }

    /// Double contraction `sum_{i,j} A_{ij} B_{ij}`.
    pub fn double_contract(&self, other: &Self) -> T {
        matrix_double_contract(&self.0, &other.0)
    }

    /// Matrix-vector product `A * v`.
    pub fn matvec(&self, v: Tensor1<DIM, T>) -> Tensor1<DIM, T> {
        let mut out = [T::zero(); DIM];
        for i in 0..DIM {
            let mut sum = T::zero();
            for j in 0..DIM {
                sum += self.0[i][j] * v.0[j];
            }
            out[i] = sum;
        }
        Tensor1(out)
    }

    /// Transpose matrix-vector product `A^T * v`.
    pub fn matvec_transpose(&self, v: Tensor1<DIM, T>) -> Tensor1<DIM, T> {
        let mut out = [T::zero(); DIM];
        for i in 0..DIM {
            let mut sum = T::zero();
            for j in 0..DIM {
                sum += self.0[j][i] * v.0[j];
            }
            out[i] = sum;
        }
        Tensor1(out)
    }

    /// Matrix-matrix product `A * B`.
    pub fn matmul(&self, other: &Self) -> Self {
        let mut data = [[T::zero(); DIM]; DIM];
        for i in 0..DIM {
            for k in 0..DIM {
                let a_ik = self.0[i][k];
                for j in 0..DIM {
                    data[i][j] += a_ik * other.0[k][j];
                }
            }
        }
        Self(data)
    }

    /// Symmetric part `0.5 * (A + A^T)`.
    pub fn symmetrize(&self) -> SymmetricTensor2<DIM, T> {
        SymmetricTensor2::from_symmetric_part(self)
    }

    /// Elementwise sum `A + B`.
    pub fn add(&self, other: &Self) -> Self {
        Self(matrix_add(&self.0, &other.0))
    }

    /// Scalar multiplication `s * A`.
    pub fn scale(&self, s: T) -> Self {
        Self(matrix_scale(&self.0, s))
    }

    /// Closed-form determinant for `DIM = 1, 2, 3`; LU with partial pivoting otherwise.
    pub fn determinant(&self) -> T {
        let m = self.0.as_slice();
        match DIM {
            1 => m[0].as_slice()[0],
            2 => {
                let r0 = m[0].as_slice();
                let r1 = m[1].as_slice();
                r0[0] * r1[1] - r0[1] * r1[0]
            }
            3 => {
                let r0 = m[0].as_slice();
                let r1 = m[1].as_slice();
                let r2 = m[2].as_slice();
                let c00 = r1[1] * r2[2] - r1[2] * r2[1];
                let c01 = r1[2] * r2[0] - r1[0] * r2[2];
                let c02 = r1[0] * r2[1] - r1[1] * r2[0];
                r0[0] * c00 + r0[1] * c01 + r0[2] * c02
            }
            _ => {
                if self.0.iter().flatten().any(|v| !T::is_finite(*v)) {
                    return T::from_f64(f64::NAN);
                }
                lu_determinant::<T, DIM>(&self.0)
            }
        }
    }

    /// Closed-form inverse for `DIM = 1, 2, 3` and LU inverse with partial pivoting
    /// for `DIM >= 4`, rejecting singular or non-finite inputs.
    pub fn inverse(&self) -> Result<Self> {
        let out = match DIM {
            1..=3 => {
                let det = self.determinant();
                if !T::is_finite(det) || det.abs() <= T::from_f64(1e-15) {
                    return Err(error("cannot invert singular or non-finite Tensor2"));
                }
                let inv_det = T::one() / det;
                let m = self.0.as_slice();
                let mut out = [[T::zero(); DIM]; DIM];
                let o = out.as_mut_slice();
                match DIM {
                    1 => {
                        o[0].as_mut_slice()[0] = inv_det;
                    }
                    2 => {
                        let r0 = m[0].as_slice();
                        let r1 = m[1].as_slice();
                        let o0 = o[0].as_mut_slice();
                        o0[0] = r1[1] * inv_det;
                        o0[1] = -r0[1] * inv_det;
                        let o1 = o[1].as_mut_slice();
                        o1[0] = -r1[0] * inv_det;
                        o1[1] = r0[0] * inv_det;
                    }
                    3 => {
                        let r0 = m[0].as_slice();
                        let r1 = m[1].as_slice();
                        let r2 = m[2].as_slice();
                        let o0 = o[0].as_mut_slice();
                        o0[0] = (r1[1] * r2[2] - r1[2] * r2[1]) * inv_det;
                        o0[1] = (r0[2] * r2[1] - r0[1] * r2[2]) * inv_det;
                        o0[2] = (r0[1] * r1[2] - r0[2] * r1[1]) * inv_det;
                        let o1 = o[1].as_mut_slice();
                        o1[0] = (r1[2] * r2[0] - r1[0] * r2[2]) * inv_det;
                        o1[1] = (r0[0] * r2[2] - r0[2] * r2[0]) * inv_det;
                        o1[2] = (r0[2] * r1[0] - r0[0] * r1[2]) * inv_det;
                        let o2 = o[2].as_mut_slice();
                        o2[0] = (r1[0] * r2[1] - r1[1] * r2[0]) * inv_det;
                        o2[1] = (r0[1] * r2[0] - r0[0] * r2[1]) * inv_det;
                        o2[2] = (r0[0] * r1[1] - r0[1] * r1[0]) * inv_det;
                    }
                    _ => unreachable!(),
                }
                out
            }
            _ => lu_inverse::<T, DIM>(&self.0)?,
        };
        if out.iter().flatten().any(|v| !T::is_finite(*v)) {
            return Err(error("Tensor2 inverse produced non-finite entry"));
        }
        Ok(Self(out))
    }

    /// Inverse transpose `(A^{-1})^T` for any dimension.
    pub fn inverse_transpose(&self) -> Result<Self> {
        self.inverse().map(|inv| inv.transpose())
    }
}

/// Symmetric rank-2 tensor in `DIM`-dimensional space, stored row-major.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct SymmetricTensor2<const DIM: usize, T = f64>(pub [[T; DIM]; DIM]);

impl<const DIM: usize, T: Scalar> Default for SymmetricTensor2<DIM, T> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<const DIM: usize, T: Scalar> SymmetricTensor2<DIM, T> {
    /// Zero symmetric rank-2 tensor.
    pub fn zero() -> Self {
        Self([[T::zero(); DIM]; DIM])
    }

    /// Identity symmetric rank-2 tensor.
    pub fn identity() -> Self {
        Self(matrix_identity())
    }

    /// Symmetric part `0.5 * (t + t^T)` of a general rank-2 tensor.
    pub fn from_symmetric_part(t: &Tensor2<DIM, T>) -> Self {
        let mut data = [[T::zero(); DIM]; DIM];
        let half = T::from_f64(0.5);
        for i in 0..DIM {
            data[i][i] = t.0[i][i];
            for j in (i + 1)..DIM {
                let avg = half * (t.0[i][j] + t.0[j][i]);
                data[i][j] = avg;
                data[j][i] = avg;
            }
        }
        Self(data)
    }

    /// Trace `sum_i S_{ii}`.
    pub fn trace(&self) -> T {
        matrix_trace(&self.0)
    }

    /// Double contraction `sum_{i,j} S_{ij} T_{ij}`.
    pub fn double_contract(&self, other: &Self) -> T {
        matrix_double_contract(&self.0, &other.0)
    }

    /// Elementwise sum `S + T`.
    pub fn add(&self, other: &Self) -> Self {
        Self(matrix_add(&self.0, &other.0))
    }

    /// Scalar multiplication `s * S`.
    pub fn scale(&self, s: T) -> Self {
        Self(matrix_scale(&self.0, s))
    }

    /// Convert to a general [`Tensor2`].
    pub const fn as_tensor2(&self) -> Tensor2<DIM, T> {
        Tensor2(self.0)
    }
}
