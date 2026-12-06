//! One-dimensional Lagrange basis on strictly increasing support points.
//!
//! # Provenance choice (ADR-0002)
//!
//! Like the quadrature rules in the sibling `quadrature` module, this basis is
//! reimplemented from the barycentric interpolation formula with zero
//! dependencies: no upstream table is transcribed and no external library is
//! imported. The validation messages are kept identical to the pre-extraction
//! core so callers observe the same error contract after the port; numerical
//! equivalence of the shape values and derivatives is checked by the
//! cross-crate parity suite.

use crate::Result;
use crate::error;

/// Barycentric Lagrange basis on support points in `[0, 1]`.
#[derive(Debug, Clone)]
pub struct Lagrange1d {
    nodes: Vec<f64>,
    barycentric_weights: Vec<f64>,
}

impl Lagrange1d {
    /// Construct a basis from strictly increasing, finite support points.
    ///
    /// Rejects fewer than two nodes, non-finite or non-increasing nodes, and
    /// node sets whose barycentric denominators overflow or vanish.
    pub fn new(nodes: Vec<f64>) -> Result<Self> {
        if nodes.len() < 2 {
            return Err(error("Lagrange1d requires at least 2 support points"));
        }
        if nodes.iter().any(|x| !x.is_finite()) {
            return Err(error("Lagrange1d support points must be finite"));
        }
        if nodes.windows(2).any(|w| w[1] <= w[0]) {
            return Err(error(
                "Lagrange1d support points must be strictly increasing",
            ));
        }
        let n = nodes.len();
        let mut weights = vec![1.0; n];
        for i in 0..n {
            let mut denom = 1.0;
            for j in 0..n {
                if i != j {
                    denom *= nodes[i] - nodes[j];
                }
            }
            if !denom.is_finite() || denom == 0.0 {
                return Err(error("degenerate Lagrange1d support points"));
            }
            weights[i] = 1.0 / denom;
        }
        Ok(Self {
            nodes,
            barycentric_weights: weights,
        })
    }

    /// Gauss-Lobatto Lagrange basis of polynomial degree `degree >= 1`.
    pub fn gauss_lobatto(degree: usize) -> Result<Self> {
        if degree == 0 {
            return Err(error("Lagrange degree must be at least 1"));
        }
        let quad = crate::base::gauss_lobatto_1d(degree + 1)?;
        let nodes = quad.into_iter().map(|q| q.point).collect();
        Self::new(nodes)
    }

    /// Polynomial degree (one less than the number of support points).
    pub fn degree(&self) -> usize {
        self.nodes.len() - 1
    }

    /// Support points in `[0, 1]`.
    pub fn nodes(&self) -> &[f64] {
        &self.nodes
    }

    /// Evaluate all shape functions `l_i(x)` at `x`.
    ///
    /// At a support point the Kronecker delta is returned directly; elsewhere
    /// the second form of the barycentric formula is normalized by the sum of
    /// its terms, giving partition of unity.
    pub fn values(&self, x: f64) -> Vec<f64> {
        let n = self.nodes.len();
        let mut vals = vec![0.0; n];
        for i in 0..n {
            if (x - self.nodes[i]).abs() <= 1e-15 {
                vals[i] = 1.0;
                return vals;
            }
        }
        let mut sum = 0.0;
        for i in 0..n {
            let term = self.barycentric_weights[i] / (x - self.nodes[i]);
            vals[i] = term;
            sum += term;
        }
        for v in &mut vals {
            *v /= sum;
        }
        vals
    }

    /// Evaluate all shape-function derivatives `l_i'(x)` at `x`.
    ///
    /// At a support point the barycentric ratio form is used; elsewhere the
    /// normalized-product form is applied.
    pub fn derivatives(&self, x: f64) -> Vec<f64> {
        let n = self.nodes.len();
        let mut derivs = vec![0.0; n];
        for k in 0..n {
            if (x - self.nodes[k]).abs() <= 1e-15 {
                let mut sum = 0.0;
                for j in 0..n {
                    if j != k {
                        let d = (self.barycentric_weights[j] / self.barycentric_weights[k])
                            / (self.nodes[k] - self.nodes[j]);
                        derivs[j] = d;
                        sum -= d;
                    }
                }
                derivs[k] = sum;
                return derivs;
            }
        }
        for i in 0..n {
            let mut d = 0.0;
            for j in 0..n {
                if j != i {
                    let mut prod = 1.0;
                    for m in 0..n {
                        if m != i && m != j {
                            prod *= x - self.nodes[m];
                        }
                    }
                    d += prod;
                }
            }
            derivs[i] = d * self.barycentric_weights[i];
        }
        derivs
    }
}
