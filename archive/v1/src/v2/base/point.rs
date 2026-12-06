#![forbid(unsafe_code)]

use crate::base::{Point2, Point3};
use crate::v2::base::{Scalar, Tensor1};
use crate::{Result, error};

/// A point in `DIM`-dimensional physical or reference space, with scalar `T`
/// (`f64` by default).
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Point<const DIM: usize, T = f64>(pub [T; DIM]);

impl<const DIM: usize, T: Scalar> Default for Point<DIM, T> {
    fn default() -> Self {
        Self::origin()
    }
}

impl<const DIM: usize, T: Scalar> Point<DIM, T> {
    /// Construct a point, rejecting any non-finite (`NaN` or `Inf`) coordinate.
    pub fn new(coords: [T; DIM]) -> Result<Self> {
        if coords.iter().any(|c| !T::is_finite(*c)) {
            return Err(error("point coordinates must be finite"));
        }
        Ok(Self(coords))
    }

    /// Return the origin `[T::zero(); DIM]`.
    pub fn origin() -> Self {
        Self([T::zero(); DIM])
    }

    /// Borrow the coordinate array.
    pub const fn coords(&self) -> &[T; DIM] {
        &self.0
    }

    /// Euclidean distance to `other`.
    pub fn distance_to(&self, other: Self) -> T {
        self.sub_point(other).norm()
    }

    /// Translate this point by displacement vector `v`.
    pub fn add_tensor(&self, v: Tensor1<DIM, T>) -> Self {
        let mut out = [T::zero(); DIM];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.0[i] + v.0[i];
        }
        Self(out)
    }

    /// Displacement vector `self - other`.
    pub fn sub_point(&self, other: Self) -> Tensor1<DIM, T> {
        let mut out = [T::zero(); DIM];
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
