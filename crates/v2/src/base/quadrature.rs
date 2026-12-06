//! One-dimensional Gauss rules on the unit interval, derived from first principles.
//!
//! # Provenance choice (ADR-0002)
//!
//! This crate **reimplements** the rules from the mathematical definitions:
//! the Legendre recurrence, Newton refinement and analytic weight formulas are
//! written here, no upstream table or constant is transcribed, and the crate
//! has zero dependencies. The alternative — sharing one core through a
//! dependency on the pre-extraction implementation — is rejected because it
//! would reintroduce the import cycle this extraction exists to remove.
//! Numerical equivalence with the pre-extraction rules is not assumed: the
//! cross-crate parity suite checks nodes and weights for degrees 1..=8 at an
//! `f64` tolerance of `1e-12` (relative, unit floor) and an `f32` tolerance of
//! `1e-6`.
//!
//! The computation stays in `f64`; narrower scalar users round the result at
//! the call boundary, following the crate's scalar-conversion discipline.

use crate::Result;
use crate::error;

/// A node/weight pair for quadrature on `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineQuadraturePoint {
    /// Quadrature node in `[0, 1]`.
    pub point: f64,
    /// Positive quadrature weight; the weights of a complete rule sum to one.
    pub weight: f64,
}

/// Evaluate the Legendre polynomial `P_n(t)` and its derivative `P_n'(t)` for
/// `t` in `[-1, 1]`, using the three-term recurrence
/// `(n + 1) P_{n+1} = (2n + 1) t P_n - n P_{n-1}`.
fn legendre_and_deriv(n: usize, t: f64) -> (f64, f64) {
    if n == 0 {
        return (1.0, 0.0);
    }
    if n == 1 {
        return (t, 1.0);
    }
    let mut p_prev = 1.0;
    let mut p_curr = t;
    for k in 1..n {
        let kf = k as f64;
        let p_next = ((2.0 * kf + 1.0) * t * p_curr - kf * p_prev) / (kf + 1.0);
        p_prev = p_curr;
        p_curr = p_next;
    }
    let nf = n as f64;
    let denom = 1.0 - t * t;
    let deriv = if denom.abs() < 1e-14 {
        // At the endpoints the recurrence denominator vanishes; the known
        // limit is P_n'(+-1) = +-n(n+1)/2.
        let sign = if t >= 0.0 || n % 2 == 1 { 1.0 } else { -1.0 };
        sign * 0.5 * nf * (nf + 1.0)
    } else {
        nf * (p_prev - t * p_curr) / denom
    };
    (p_curr, deriv)
}

/// `n`-point Gauss-Legendre rule on `[0, 1]`, exact for polynomials of degree
/// `<= 2*n - 1`.
///
/// Roots of `P_n` are refined by Newton iteration from the cosine initial guess
/// and weighted by `2 / ((1 - t^2) P_n'(t)^2)`, mapped to `[0, 1]` by halving.
/// Returns an error for `n == 0` or if any node or weight is not finite and
/// positive.
pub fn gauss_legendre_1d(n: usize) -> Result<Vec<LineQuadraturePoint>> {
    if n == 0 {
        return Err(error("Gauss-Legendre quadrature requires at least 1 point"));
    }
    let pi = std::f64::consts::PI;
    let nf = n as f64;
    let mut points = Vec::with_capacity(n);
    for k in 0..n {
        let mut t = -(pi * (k as f64 + 0.75) / (nf + 0.5)).cos();
        for _ in 0..50 {
            let (p, dp) = legendre_and_deriv(n, t);
            let step = p / dp;
            t -= step;
            if step.abs() <= 1e-15 {
                break;
            }
        }
        let (_, dp) = legendre_and_deriv(n, t);
        let w = 2.0 / ((1.0 - t * t) * dp * dp);
        let x = 0.5 * (1.0 + t);
        let weight = 0.5 * w;
        if !x.is_finite() || !weight.is_finite() || weight <= 0.0 {
            return Err(error("nonfinite Gauss-Legendre quadrature point"));
        }
        points.push(LineQuadraturePoint { point: x, weight });
    }
    Ok(points)
}

/// `n`-point Gauss-Lobatto rule on `[0, 1]` (`n >= 2`), exact for polynomials
/// of degree `<= 2*n - 3`.
///
/// The endpoints are included with weight `1 / (n(n-1))`; the interior roots
/// of `P_{n-1}'` are refined by Newton iteration and weighted by
/// `1 / (n(n-1) P_{n-1}(t)^2)`. Returns an error for `n < 2` or if any node or
/// weight is not finite and positive.
pub fn gauss_lobatto_1d(n: usize) -> Result<Vec<LineQuadraturePoint>> {
    if n < 2 {
        return Err(error("Gauss-Lobatto quadrature requires at least 2 points"));
    }
    let m = n - 1;
    let mf = m as f64;
    let nf = n as f64;
    let pi = std::f64::consts::PI;
    let end_w = 1.0 / (nf * mf);
    let mut points = Vec::with_capacity(n);
    points.push(LineQuadraturePoint {
        point: 0.0,
        weight: end_w,
    });
    for k in 1..m {
        let mut t = -(pi * (k as f64) / mf).cos();
        for _ in 0..60 {
            let (p, dp) = legendre_and_deriv(m, t);
            let d2p = (2.0 * t * dp - mf * nf * p) / (1.0 - t * t);
            let step = dp / d2p;
            t -= step;
            if step.abs() <= 1e-15 {
                break;
            }
        }
        let (p, _) = legendre_and_deriv(m, t);
        let weight = 1.0 / (nf * mf * p * p);
        let x = 0.5 * (1.0 + t);
        if !x.is_finite() || !weight.is_finite() || weight <= 0.0 {
            return Err(error("nonfinite Gauss-Lobatto quadrature point"));
        }
        points.push(LineQuadraturePoint { point: x, weight });
    }
    points.push(LineQuadraturePoint {
        point: 1.0,
        weight: end_w,
    });
    Ok(points)
}

use crate::base::{Point, Scalar};
use crate::parallel::par_map_indexed;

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
        if points.iter().any(|p| p.0.iter().any(|c| !T::is_finite(*c))) {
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
