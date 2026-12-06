#![forbid(unsafe_code)]

use crate::high_order::{gauss_legendre_1d, gauss_lobatto_1d};
use crate::quadrature::LineQuadraturePoint;
use crate::v2::base::{Point, Scalar};
use crate::v2::parallel::par_map_indexed;
use crate::{Result, error};

/// Quadrature rule on a `DIM`-dimensional reference cell with scalar `T`.
#[derive(Debug, Clone, PartialEq)]
pub struct Quadrature<const DIM: usize, T = f64> {
    points: Vec<Point<DIM, T>>,
    weights: Vec<T>,
}

impl<const DIM: usize, T: Scalar> Quadrature<DIM, T> {
    /// Construct a quadrature rule after validating non-emptiness, matching lengths,
    /// and finiteness of all coordinates and weights.
    pub fn new(points: Vec<Point<DIM, T>>, weights: Vec<T>) -> Result<Self> {
        if points.is_empty() {
            return Err(error("quadrature rule must not be empty"));
        }
        if points.len() != weights.len() {
            return Err(error("quadrature points and weights length mismatch"));
        }
        if points
            .iter()
            .any(|p| p.0.iter().any(|c| !T::is_finite(*c)))
        {
            return Err(error("quadrature point coordinates must be finite"));
        }
        if weights.iter().any(|w| !T::is_finite(*w)) {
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
    pub fn points(&self) -> &[Point<DIM, T>] {
        &self.points
    }

    /// Slice of all quadrature weights.
    pub fn weights(&self) -> &[T] {
        &self.weights
    }

    /// Quadrature point at index `q`.
    pub fn point(&self, q: usize) -> Point<DIM, T> {
        self.points[q]
    }

    /// Quadrature weight at index `q`.
    pub fn weight(&self, q: usize) -> T {
        self.weights[q]
    }

    /// Build a tensor-product Gauss-Legendre rule on `[0, 1]^DIM` with `n_1d`
    /// points per axis, exact for polynomials of coordinate degree `<= 2*n_1d - 1`.
    ///
    /// The frozen 1D rule stays in `f64`; its points and weights are converted
    /// with [`Scalar::from_f64`] for `T != f64`.
    pub fn gauss_legendre(n_1d: usize) -> Result<Self> {
        let rule_1d = gauss_legendre_1d(n_1d)?;
        Self::from_tensor_product_1d(&rule_1d)
    }

    /// Build a tensor-product Gauss-Lobatto rule on `[0, 1]^DIM` (`n_1d >= 2`)
    /// with `n_1d` points per axis, exact for polynomials of coordinate degree `<= 2*n_1d - 3`.
    pub fn gauss_lobatto(n_1d: usize) -> Result<Self> {
        let rule_1d = gauss_lobatto_1d(n_1d)?;
        Self::from_tensor_product_1d(&rule_1d)
    }

    /// Construct a `DIM`-dimensional tensor-product quadrature rule from a 1D rule on `[0, 1]`.
    fn from_tensor_product_1d(rule_1d: &[LineQuadraturePoint]) -> Result<Self> {
        if rule_1d.is_empty() {
            return Err(error("1D quadrature rule must not be empty"));
        }
        let n = rule_1d.len();
        let dim = u32::try_from(DIM)
            .map_err(|_| error("quadrature dimension exceeds the supported range"))?;
        let total = n
            .checked_pow(dim)
            .ok_or_else(|| error("quadrature point count overflow"))?;
        // Indexed collection keeps the frozen tensor-product order (and every
        // floating-point operation) bit-identical across build configurations.
        let mapped = par_map_indexed(total, |linear| {
            let mut coords = [T::zero(); DIM];
            let mut w = T::one();
            let mut rem = linear;
            for coord in &mut coords {
                let i = rem % n;
                rem /= n;
                let qp = rule_1d[i];
                *coord = T::from_f64(qp.point);
                w *= T::from_f64(qp.weight);
            }
            (Point(coords), w)
        });
        let mut points = Vec::with_capacity(mapped.len());
        let mut weights = Vec::with_capacity(mapped.len());
        for (point, weight) in mapped {
            points.push(point);
            weights.push(weight);
        }
        Self::new(points, weights)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_product_1d_rejects_overflowing_point_count() {
        // 70_000^4 exceeds usize::MAX on 64-bit targets; the conversion must be
        // rejected before allocating the quadrature arrays.
        let rule = vec![
            LineQuadraturePoint {
                point: 0.5,
                weight: 1.0,
            };
            70_000
        ];
        assert!(Quadrature::<4>::from_tensor_product_1d(&rule).is_err());
    }
}
