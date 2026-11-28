//! Dimension-independent geometry, tensors, and tensor-product quadrature (ADR-0014).
//!
//! All types and algorithms in this module are implemented from first principles
//! under ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::{Point2, Point3};
use crate::high_order::{gauss_legendre_1d, gauss_lobatto_1d};
use crate::quadrature::LineQuadraturePoint;
use crate::{Result, error};
use std::ops::{Add, Mul, Neg, Sub};

/// Compute the trace of a `DIM x DIM` row-major array.
fn matrix_trace<const DIM: usize>(m: &[[f64; DIM]; DIM]) -> f64 {
    let mut sum = 0.0;
    for (i, row) in m.iter().enumerate() {
        sum += row[i];
    }
    sum
}

/// Compute the Frobenius inner product `sum_{i,j} A_{ij} B_{ij}`.
fn matrix_double_contract<const DIM: usize>(a: &[[f64; DIM]; DIM], b: &[[f64; DIM]; DIM]) -> f64 {
    let mut sum = 0.0;
    for i in 0..DIM {
        for j in 0..DIM {
            sum += a[i][j] * b[i][j];
        }
    }
    sum
}

/// Elementwise sum of two `DIM x DIM` row-major arrays.
fn matrix_add<const DIM: usize>(a: &[[f64; DIM]; DIM], b: &[[f64; DIM]; DIM]) -> [[f64; DIM]; DIM] {
    let mut out = [[0.0; DIM]; DIM];
    for i in 0..DIM {
        for j in 0..DIM {
            out[i][j] = a[i][j] + b[i][j];
        }
    }
    out
}

/// Scalar multiple of a `DIM x DIM` row-major array.
fn matrix_scale<const DIM: usize>(a: &[[f64; DIM]; DIM], s: f64) -> [[f64; DIM]; DIM] {
    let mut out = [[0.0; DIM]; DIM];
    for i in 0..DIM {
        for j in 0..DIM {
            out[i][j] = a[i][j] * s;
        }
    }
    out
}

/// `DIM x DIM` identity array.
const fn matrix_identity<const DIM: usize>() -> [[f64; DIM]; DIM] {
    let mut out = [[0.0; DIM]; DIM];
    let mut i = 0;
    while i < DIM {
        out[i][i] = 1.0;
        i += 1;
    }
    out
}

/// A point in `DIM`-dimensional physical or reference space.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Point<const DIM: usize>(pub [f64; DIM]);

impl<const DIM: usize> Default for Point<DIM> {
    fn default() -> Self {
        Self::origin()
    }
}

impl<const DIM: usize> Point<DIM> {
    /// Construct a point, rejecting any non-finite (`NaN` or `Inf`) coordinate.
    pub fn new(coords: [f64; DIM]) -> Result<Self> {
        if coords.iter().any(|c| !c.is_finite()) {
            return Err(error("point coordinates must be finite"));
        }
        Ok(Self(coords))
    }

    /// Return the origin `[0.0; DIM]`.
    pub const fn origin() -> Self {
        Self([0.0; DIM])
    }

    /// Borrow the coordinate array.
    pub const fn coords(&self) -> &[f64; DIM] {
        &self.0
    }

    /// Euclidean distance to `other`.
    pub fn distance_to(&self, other: Self) -> f64 {
        self.sub_point(other).norm()
    }

    /// Translate this point by displacement vector `v`.
    pub fn add_tensor(&self, v: Tensor1<DIM>) -> Self {
        let mut out = [0.0; DIM];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.0[i] + v.0[i];
        }
        Self(out)
    }

    /// Displacement vector `self - other`.
    pub fn sub_point(&self, other: Self) -> Tensor1<DIM> {
        let mut out = [0.0; DIM];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.0[i] - other.0[i];
        }
        Tensor1(out)
    }
}

impl From<Point2> for Point<2> {
    fn from(p: Point2) -> Self {
        Self([p.x, p.y])
    }
}

impl From<Point3> for Point<3> {
    fn from(p: Point3) -> Self {
        Self([p.x, p.y, p.z])
    }
}

impl TryFrom<Point<2>> for Point2 {
    type Error = crate::Error;

    fn try_from(p: Point<2>) -> Result<Self> {
        Point2::new(p.0[0], p.0[1])
    }
}

impl TryFrom<Point<3>> for Point3 {
    type Error = crate::Error;

    fn try_from(p: Point<3>) -> Result<Self> {
        Point3::new(p.0[0], p.0[1], p.0[2])
    }
}

/// Rank-1 tensor (vector) in `DIM`-dimensional space.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Tensor1<const DIM: usize>(pub [f64; DIM]);

impl<const DIM: usize> Default for Tensor1<DIM> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<const DIM: usize> Tensor1<DIM> {
    /// Zero vector.
    pub const fn zero() -> Self {
        Self([0.0; DIM])
    }

    /// Construct from raw components.
    pub const fn new(v: [f64; DIM]) -> Self {
        Self(v)
    }

    /// Euclidean dot product.
    pub fn dot(&self, other: Self) -> f64 {
        let mut sum = 0.0;
        for i in 0..DIM {
            sum += self.0[i] * other.0[i];
        }
        sum
    }

    /// Squared Euclidean norm.
    pub fn norm_sq(&self) -> f64 {
        self.dot(*self)
    }

    /// Euclidean norm.
    pub fn norm(&self) -> f64 {
        self.norm_sq().sqrt()
    }

    /// Componentwise vector sum.
    pub fn add(&self, other: Self) -> Self {
        let mut out = [0.0; DIM];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.0[i] + other.0[i];
        }
        Self(out)
    }

    /// Componentwise vector difference.
    pub fn sub(&self, other: Self) -> Self {
        let mut out = [0.0; DIM];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.0[i] - other.0[i];
        }
        Self(out)
    }

    /// Scalar multiplication.
    pub fn scale(&self, s: f64) -> Self {
        let mut out = [0.0; DIM];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.0[i] * s;
        }
        Self(out)
    }

    /// Outer product `(self \otimes other)_{ij} = self_i * other_j`.
    pub fn outer_product(&self, other: Self) -> Tensor2<DIM> {
        let mut data = [[0.0; DIM]; DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                data[i][j] = self.0[i] * other.0[j];
            }
        }
        Tensor2(data)
    }
}

impl<const DIM: usize> Add for Tensor1<DIM> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Tensor1::add(&self, rhs)
    }
}

impl<const DIM: usize> Sub for Tensor1<DIM> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Tensor1::sub(&self, rhs)
    }
}

impl<const DIM: usize> Mul<f64> for Tensor1<DIM> {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self {
        self.scale(rhs)
    }
}

impl<const DIM: usize> Mul<Tensor1<DIM>> for f64 {
    type Output = Tensor1<DIM>;

    fn mul(self, rhs: Tensor1<DIM>) -> Tensor1<DIM> {
        rhs.scale(self)
    }
}

impl<const DIM: usize> Neg for Tensor1<DIM> {
    type Output = Self;

    fn neg(self) -> Self {
        let mut out = [0.0; DIM];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = -self.0[i];
        }
        Self(out)
    }
}

/// Rank-2 tensor in `DIM`-dimensional space, stored row-major as `data[row][col]`.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Tensor2<const DIM: usize>(pub [[f64; DIM]; DIM]);

impl<const DIM: usize> Default for Tensor2<DIM> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<const DIM: usize> Tensor2<DIM> {
    /// Zero rank-2 tensor.
    pub const fn zero() -> Self {
        Self([[0.0; DIM]; DIM])
    }

    /// Identity rank-2 tensor.
    pub const fn identity() -> Self {
        Self(matrix_identity())
    }

    /// Assemble a tensor whose column `j` is `cols[j]`.
    pub fn from_columns(cols: [Tensor1<DIM>; DIM]) -> Self {
        let mut data = [[0.0; DIM]; DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                data[i][j] = cols[j].0[i];
            }
        }
        Self(data)
    }

    /// Matrix transpose.
    pub fn transpose(&self) -> Self {
        let mut data = [[0.0; DIM]; DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                data[i][j] = self.0[j][i];
            }
        }
        Self(data)
    }

    /// Matrix trace `sum_i A_{ii}`.
    pub fn trace(&self) -> f64 {
        matrix_trace(&self.0)
    }

    /// Double contraction `sum_{i,j} A_{ij} B_{ij}`.
    pub fn double_contract(&self, other: &Self) -> f64 {
        matrix_double_contract(&self.0, &other.0)
    }

    /// Matrix-vector product `A * v`.
    pub fn matvec(&self, v: Tensor1<DIM>) -> Tensor1<DIM> {
        let mut out = [0.0; DIM];
        for i in 0..DIM {
            let mut sum = 0.0;
            for j in 0..DIM {
                sum += self.0[i][j] * v.0[j];
            }
            out[i] = sum;
        }
        Tensor1(out)
    }

    /// Transpose matrix-vector product `A^T * v`.
    pub fn matvec_transpose(&self, v: Tensor1<DIM>) -> Tensor1<DIM> {
        let mut out = [0.0; DIM];
        for i in 0..DIM {
            let mut sum = 0.0;
            for j in 0..DIM {
                sum += self.0[j][i] * v.0[j];
            }
            out[i] = sum;
        }
        Tensor1(out)
    }

    /// Matrix-matrix product `A * B`.
    pub fn matmul(&self, other: &Self) -> Self {
        let mut data = [[0.0; DIM]; DIM];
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
    pub fn symmetrize(&self) -> SymmetricTensor2<DIM> {
        SymmetricTensor2::from_symmetric_part(self)
    }

    /// Elementwise sum `A + B`.
    pub fn add(&self, other: &Self) -> Self {
        Self(matrix_add(&self.0, &other.0))
    }

    /// Scalar multiplication `s * A`.
    pub fn scale(&self, s: f64) -> Self {
        Self(matrix_scale(&self.0, s))
    }

    /// Exact determinant for `DIM = 1, 2, 3`.
    pub fn determinant(&self) -> f64 {
        const {
            assert!(DIM >= 1 && DIM <= 3);
        }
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
            _ => unreachable!(),
        }
    }

    /// Exact matrix inverse for `DIM = 1, 2, 3`, rejecting singular or non-finite inputs.
    pub fn inverse(&self) -> Result<Self> {
        const {
            assert!(DIM >= 1 && DIM <= 3);
        }
        let det = self.determinant();
        if !det.is_finite() || det.abs() <= 1e-15 {
            return Err(error("cannot invert singular or non-finite Tensor2"));
        }
        let inv_det = 1.0 / det;
        let m = self.0.as_slice();
        let mut out = [[0.0; DIM]; DIM];
        {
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
        }
        if out.iter().flatten().any(|v| !v.is_finite()) {
            return Err(error("Tensor2 inverse produced non-finite entry"));
        }
        Ok(Self(out))
    }

    /// Exact inverse transpose `(A^{-1})^T` for `DIM = 1, 2, 3`.
    pub fn inverse_transpose(&self) -> Result<Self> {
        const {
            assert!(DIM >= 1 && DIM <= 3);
        }
        self.inverse().map(|inv| inv.transpose())
    }
}

/// Symmetric rank-2 tensor in `DIM`-dimensional space, stored row-major.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct SymmetricTensor2<const DIM: usize>(pub [[f64; DIM]; DIM]);

impl<const DIM: usize> Default for SymmetricTensor2<DIM> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<const DIM: usize> SymmetricTensor2<DIM> {
    /// Zero symmetric rank-2 tensor.
    pub const fn zero() -> Self {
        Self([[0.0; DIM]; DIM])
    }

    /// Identity symmetric rank-2 tensor.
    pub const fn identity() -> Self {
        Self(matrix_identity())
    }

    /// Symmetric part `0.5 * (t + t^T)` of a general rank-2 tensor.
    pub fn from_symmetric_part(t: &Tensor2<DIM>) -> Self {
        let mut data = [[0.0; DIM]; DIM];
        for i in 0..DIM {
            data[i][i] = t.0[i][i];
            for j in (i + 1)..DIM {
                let avg = 0.5 * (t.0[i][j] + t.0[j][i]);
                data[i][j] = avg;
                data[j][i] = avg;
            }
        }
        Self(data)
    }

    /// Trace `sum_i S_{ii}`.
    pub fn trace(&self) -> f64 {
        matrix_trace(&self.0)
    }

    /// Double contraction `sum_{i,j} S_{ij} T_{ij}`.
    pub fn double_contract(&self, other: &Self) -> f64 {
        matrix_double_contract(&self.0, &other.0)
    }

    /// Elementwise sum `S + T`.
    pub fn add(&self, other: &Self) -> Self {
        Self(matrix_add(&self.0, &other.0))
    }

    /// Scalar multiplication `s * S`.
    pub fn scale(&self, s: f64) -> Self {
        Self(matrix_scale(&self.0, s))
    }

    /// Convert to a general [`Tensor2`].
    pub const fn as_tensor2(&self) -> Tensor2<DIM> {
        Tensor2(self.0)
    }
}

/// Quadrature rule on a `DIM`-dimensional reference cell.
#[derive(Debug, Clone, PartialEq)]
pub struct Quadrature<const DIM: usize> {
    points: Vec<Point<DIM>>,
    weights: Vec<f64>,
}

impl<const DIM: usize> Quadrature<DIM> {
    /// Construct a quadrature rule after validating non-emptiness, matching lengths,
    /// and finiteness of all coordinates and weights.
    pub fn new(points: Vec<Point<DIM>>, weights: Vec<f64>) -> Result<Self> {
        if points.is_empty() {
            return Err(error("quadrature rule must not be empty"));
        }
        if points.len() != weights.len() {
            return Err(error("quadrature points and weights length mismatch"));
        }
        if points.iter().any(|p| p.0.iter().any(|c| !c.is_finite())) {
            return Err(error("quadrature point coordinates must be finite"));
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(error("quadrature weights must be finite"));
        }
        Ok(Self { points, weights })
    }

    /// Number of quadrature points.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the quadrature rule contains no points.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Slice of all quadrature points.
    pub fn points(&self) -> &[Point<DIM>] {
        &self.points
    }

    /// Slice of all quadrature weights.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Quadrature point at index `q`.
    pub fn point(&self, q: usize) -> Point<DIM> {
        self.points[q]
    }

    /// Quadrature weight at index `q`.
    pub fn weight(&self, q: usize) -> f64 {
        self.weights[q]
    }

    /// Build a tensor-product Gauss-Legendre rule on `[0, 1]^DIM` (`DIM = 1, 2, 3`)
    /// with `n_1d` points per axis, exact for polynomials of coordinate degree `<= 2*n_1d - 1`.
    pub fn gauss_legendre(n_1d: usize) -> Result<Self> {
        const {
            assert!(DIM >= 1 && DIM <= 3);
        }
        let rule_1d = gauss_legendre_1d(n_1d)?;
        Self::from_tensor_product_1d(&rule_1d)
    }

    /// Build a tensor-product Gauss-Lobatto rule on `[0, 1]^DIM` (`DIM = 1, 2, 3`, `n_1d >= 2`)
    /// with `n_1d` points per axis, exact for polynomials of coordinate degree `<= 2*n_1d - 3`.
    pub fn gauss_lobatto(n_1d: usize) -> Result<Self> {
        const {
            assert!(DIM >= 1 && DIM <= 3);
        }
        let rule_1d = gauss_lobatto_1d(n_1d)?;
        Self::from_tensor_product_1d(&rule_1d)
    }

    /// Construct a `DIM`-dimensional tensor-product quadrature rule from a 1D rule on `[0, 1]`.
    fn from_tensor_product_1d(rule_1d: &[LineQuadraturePoint]) -> Result<Self> {
        const {
            assert!(DIM >= 1 && DIM <= 3);
        }
        if rule_1d.is_empty() {
            return Err(error("1D quadrature rule must not be empty"));
        }
        let n = rule_1d.len();
        let total = n
            .checked_pow(DIM as u32)
            .ok_or_else(|| error("quadrature point count overflow"))?;
        let mut points = Vec::with_capacity(total);
        let mut weights = Vec::with_capacity(total);
        for linear in 0..total {
            let mut coords = [0.0; DIM];
            let mut w = 1.0;
            let mut rem = linear;
            for coord in &mut coords {
                let i = rem % n;
                rem /= n;
                let qp = rule_1d[i];
                *coord = qp.point;
                w *= qp.weight;
            }
            points.push(Point(coords));
            weights.push(w);
        }
        Self::new(points, weights)
    }
}
