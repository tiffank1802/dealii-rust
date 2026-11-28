//! Higher-order scalar Lagrange finite elements (`FE_Q(p)` and `FE_SimplexP(p)`),
//! arbitrary-order Gauss-Legendre / Gauss-Lobatto quadrature, global DoF
//! numbering, and Poisson assembly (RFC-0009 / ADR-0012).
//!
//! Conceptually aligned with deal.II's `FE_Q` and `FE_SimplexP` families, all
//! quadrature nodes, basis functions, DoF maps, and assemblers in this module
//! are derived and implemented from first principles under ADR-0002 with zero
//! external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::{Point2, Point3};
use crate::fe::AffineTriangle;
use crate::grid::{Mesh2, VertexId};
use crate::hex::{HexMesh, TrilinearHex, HEX_EDGE_VERTICES, HEX_FACE_VERTICES};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::quad::{BilinearMap, QuadMesh};
use crate::quadrature::LineQuadraturePoint;
use crate::tetra::{AffineTet, TetMesh};
use crate::{error, Result};
use std::collections::{BTreeMap, BTreeSet};

/// Evaluate Legendre polynomial `P_n(t)` and its first derivative `P_n'(t)`
/// for `t in [-1, 1]`.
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
        let sign = if t >= 0.0 || n % 2 == 1 { 1.0 } else { -1.0 };
        sign * 0.5 * nf * (nf + 1.0)
    } else {
        nf * (p_prev - t * p_curr) / denom
    };
    (p_curr, deriv)
}

/// `n`-point Gauss-Legendre quadrature rule on `[0, 1]`, exact for polynomials
/// of degree `<= 2*n - 1`. Computed from first principles via Newton-Raphson.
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

/// `n`-point Gauss-Lobatto quadrature rule on `[0, 1]` (`n >= 2`), exact for
/// polynomials of degree `<= 2*n - 3`.
///
/// The nodes include `0.0` and `1.0`, are symmetric, and match deal.II's
/// default `FE_Q` support points: equidistant for degree 1 (`n=2`) and degree 2
/// (`n=3`), and well-conditioned Gauss-Lobatto nodes for degree `>= 3`.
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

/// 1D Lagrange basis on strictly increasing support points in `[0, 1]`.
#[derive(Debug, Clone)]
pub struct Lagrange1d {
    nodes: Vec<f64>,
    barycentric_weights: Vec<f64>,
}

impl Lagrange1d {
    /// Construct a 1D Lagrange basis from strictly increasing support points.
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

    /// Gauss-Lobatto 1D Lagrange basis of polynomial degree `degree >= 1`.
    pub fn gauss_lobatto(degree: usize) -> Result<Self> {
        if degree == 0 {
            return Err(error("Lagrange degree must be at least 1"));
        }
        let quad = gauss_lobatto_1d(degree + 1)?;
        let nodes = quad.into_iter().map(|q| q.point).collect();
        Self::new(nodes)
    }

    /// Polynomial degree.
    pub fn degree(&self) -> usize {
        self.nodes.len() - 1
    }

    /// Support points in `[0, 1]`.
    pub fn nodes(&self) -> &[f64] {
        &self.nodes
    }

    /// Evaluate all 1D shape functions `l_i(x)` at `x`.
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

    /// Evaluate all 1D derivatives `l_i'(x)` at `x`.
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
        let vals = self.values(x);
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
        let _ = vals;
        derivs
    }
}

/// Tensor-product scalar Lagrange element `Q_p` on the unit square `[0, 1]^2`.
///
/// Local DoF ordering is lexicographic: `index(ix, iy) = iy * (p + 1) + ix`.
#[derive(Debug, Clone)]
pub struct FeQ2d {
    basis: Lagrange1d,
    support_points: Vec<Point2>,
}

impl FeQ2d {
    /// Construct `Q_degree` on `[0, 1]^2` (`degree >= 1`) with Gauss-Lobatto
    /// support points.
    pub fn new(degree: usize) -> Result<Self> {
        let basis = Lagrange1d::gauss_lobatto(degree)?;
        let m = degree + 1;
        let mut support_points = Vec::with_capacity(m * m);
        for iy in 0..m {
            for ix in 0..m {
                support_points.push(Point2::new(basis.nodes()[ix], basis.nodes()[iy])?);
            }
        }
        Ok(Self {
            basis,
            support_points,
        })
    }

    pub fn degree(&self) -> usize {
        self.basis.degree()
    }

    pub fn dof_count(&self) -> usize {
        self.support_points.len()
    }

    pub fn support_points(&self) -> &[Point2] {
        &self.support_points
    }

    pub fn shape_values(&self, p: Point2) -> Vec<f64> {
        let vx = self.basis.values(p.x);
        let vy = self.basis.values(p.y);
        let m = vx.len();
        let mut out = Vec::with_capacity(m * m);
        for &y in &vy {
            for &x in &vx {
                out.push(x * y);
            }
        }
        out
    }

    pub fn reference_gradients(&self, p: Point2) -> Vec<[f64; 2]> {
        let vx = self.basis.values(p.x);
        let vy = self.basis.values(p.y);
        let dx = self.basis.derivatives(p.x);
        let dy = self.basis.derivatives(p.y);
        let m = vx.len();
        let mut out = Vec::with_capacity(m * m);
        for iy in 0..m {
            for ix in 0..m {
                out.push([dx[ix] * vy[iy], vx[ix] * dy[iy]]);
            }
        }
        out
    }
}

/// Tensor-product scalar Lagrange element `Q_p` on the unit cube `[0, 1]^3`.
///
/// Local DoF ordering is lexicographic:
/// `index(ix, iy, iz) = (iz * (p + 1) + iy) * (p + 1) + ix`.
#[derive(Debug, Clone)]
pub struct FeQ3d {
    basis: Lagrange1d,
    support_points: Vec<Point3>,
}

impl FeQ3d {
    /// Construct `Q_degree` on `[0, 1]^3` (`degree >= 1`) with Gauss-Lobatto
    /// support points.
    pub fn new(degree: usize) -> Result<Self> {
        let basis = Lagrange1d::gauss_lobatto(degree)?;
        let m = degree + 1;
        let mut support_points = Vec::with_capacity(m * m * m);
        for iz in 0..m {
            for iy in 0..m {
                for ix in 0..m {
                    support_points.push(Point3::new(
                        basis.nodes()[ix],
                        basis.nodes()[iy],
                        basis.nodes()[iz],
                    )?);
                }
            }
        }
        Ok(Self {
            basis,
            support_points,
        })
    }

    pub fn degree(&self) -> usize {
        self.basis.degree()
    }

    pub fn dof_count(&self) -> usize {
        self.support_points.len()
    }

    pub fn support_points(&self) -> &[Point3] {
        &self.support_points
    }

    pub fn shape_values(&self, p: Point3) -> Vec<f64> {
        let vx = self.basis.values(p.x);
        let vy = self.basis.values(p.y);
        let vz = self.basis.values(p.z);
        let m = vx.len();
        let mut out = Vec::with_capacity(m * m * m);
        for &z in &vz {
            for &y in &vy {
                for &x in &vx {
                    out.push(x * y * z);
                }
            }
        }
        out
    }

    pub fn reference_gradients(&self, p: Point3) -> Vec<[f64; 3]> {
        let vx = self.basis.values(p.x);
        let vy = self.basis.values(p.y);
        let vz = self.basis.values(p.z);
        let dx = self.basis.derivatives(p.x);
        let dy = self.basis.derivatives(p.y);
        let dz = self.basis.derivatives(p.z);
        let m = vx.len();
        let mut out = Vec::with_capacity(m * m * m);
        for iz in 0..m {
            for iy in 0..m {
                for ix in 0..m {
                    out.push([
                        dx[ix] * vy[iy] * vz[iz],
                        vx[ix] * dy[iy] * vz[iz],
                        vx[ix] * vy[iy] * dz[iz],
                    ]);
                }
            }
        }
        out
    }
}

/// Higher-order Lagrange simplex element `P_p` on the reference triangle
/// `{(xi, eta) : xi >= 0, eta >= 0, xi + eta <= 1}` for `degree in 1..=3`.
///
/// Local DoF ordering:
/// - Vertices: `0 = (0,0)`, `1 = (1,0)`, `2 = (0,1)`.
/// - Edge interiors in canonical local edge order `(0,1)`, `(1,2)`, `(2,0)`.
/// - Cell interior (for `degree == 3`): `(1/3, 1/3)`.
#[derive(Debug, Clone)]
pub struct FeSimplexP2d {
    degree: usize,
    support_points: Vec<Point2>,
}

impl FeSimplexP2d {
    pub fn new(degree: usize) -> Result<Self> {
        let support_points = match degree {
            1 => vec![
                Point2::new(0.0, 0.0)?,
                Point2::new(1.0, 0.0)?,
                Point2::new(0.0, 1.0)?,
            ],
            2 => vec![
                Point2::new(0.0, 0.0)?,
                Point2::new(1.0, 0.0)?,
                Point2::new(0.0, 1.0)?,
                Point2::new(0.5, 0.0)?,
                Point2::new(0.5, 0.5)?,
                Point2::new(0.0, 0.5)?,
            ],
            3 => vec![
                Point2::new(0.0, 0.0)?,
                Point2::new(1.0, 0.0)?,
                Point2::new(0.0, 1.0)?,
                // Edge (0, 1)
                Point2::new(1.0 / 3.0, 0.0)?,
                Point2::new(2.0 / 3.0, 0.0)?,
                // Edge (1, 2)
                Point2::new(2.0 / 3.0, 1.0 / 3.0)?,
                Point2::new(1.0 / 3.0, 2.0 / 3.0)?,
                // Edge (2, 0)
                Point2::new(0.0, 2.0 / 3.0)?,
                Point2::new(0.0, 1.0 / 3.0)?,
                // Interior
                Point2::new(1.0 / 3.0, 1.0 / 3.0)?,
            ],
            _ => {
                return Err(error(
                    "FeSimplexP2d supports polynomial degrees 1, 2, and 3",
                ))
            }
        };
        Ok(Self {
            degree,
            support_points,
        })
    }

    pub fn degree(&self) -> usize {
        self.degree
    }

    pub fn dof_count(&self) -> usize {
        self.support_points.len()
    }

    pub fn support_points(&self) -> &[Point2] {
        &self.support_points
    }

    pub fn shape_values(&self, p: Point2) -> Vec<f64> {
        let l0 = 1.0 - p.x - p.y;
        let l1 = p.x;
        let l2 = p.y;
        match self.degree {
            1 => vec![l0, l1, l2],
            2 => vec![
                l0 * (2.0 * l0 - 1.0),
                l1 * (2.0 * l1 - 1.0),
                l2 * (2.0 * l2 - 1.0),
                4.0 * l0 * l1,
                4.0 * l1 * l2,
                4.0 * l2 * l0,
            ],
            3 => vec![
                0.5 * l0 * (3.0 * l0 - 1.0) * (3.0 * l0 - 2.0),
                0.5 * l1 * (3.0 * l1 - 1.0) * (3.0 * l1 - 2.0),
                0.5 * l2 * (3.0 * l2 - 1.0) * (3.0 * l2 - 2.0),
                4.5 * l0 * l1 * (3.0 * l0 - 1.0),
                4.5 * l0 * l1 * (3.0 * l1 - 1.0),
                4.5 * l1 * l2 * (3.0 * l1 - 1.0),
                4.5 * l1 * l2 * (3.0 * l2 - 1.0),
                4.5 * l2 * l0 * (3.0 * l2 - 1.0),
                4.5 * l2 * l0 * (3.0 * l0 - 1.0),
                27.0 * l0 * l1 * l2,
            ],
            _ => unreachable!(),
        }
    }

    pub fn reference_gradients(&self, p: Point2) -> Vec<[f64; 2]> {
        let l = [1.0 - p.x - p.y, p.x, p.y];
        let dl = [[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]];
        let grad_vertex_p2 = |i: usize| -> [f64; 2] {
            let f = 4.0 * l[i] - 1.0;
            [f * dl[i][0], f * dl[i][1]]
        };
        let grad_edge_p2 = |i: usize, j: usize| -> [f64; 2] {
            [
                4.0 * (dl[i][0] * l[j] + l[i] * dl[j][0]),
                4.0 * (dl[i][1] * l[j] + l[i] * dl[j][1]),
            ]
        };
        let grad_vertex_p3 = |i: usize| -> [f64; 2] {
            // d/dl [0.5 * l * (3l - 1) * (3l - 2)] = 0.5 * (27 l^2 - 18 l + 2)
            let f = 0.5 * (27.0 * l[i] * l[i] - 18.0 * l[i] + 2.0);
            [f * dl[i][0], f * dl[i][1]]
        };
        let grad_edge_p3 = |i: usize, j: usize| -> [f64; 2] {
            // 4.5 * l_i * l_j * (3 l_i - 1) = 4.5 * (3 l_i^2 - l_i) * l_j
            let df_i = 4.5 * (6.0 * l[i] - 1.0) * l[j];
            let df_j = 4.5 * l[i] * (3.0 * l[i] - 1.0);
            [
                df_i * dl[i][0] + df_j * dl[j][0],
                df_i * dl[i][1] + df_j * dl[j][1],
            ]
        };
        match self.degree {
            1 => vec![dl[0], dl[1], dl[2]],
            2 => vec![
                grad_vertex_p2(0),
                grad_vertex_p2(1),
                grad_vertex_p2(2),
                grad_edge_p2(0, 1),
                grad_edge_p2(1, 2),
                grad_edge_p2(2, 0),
            ],
            3 => vec![
                grad_vertex_p3(0),
                grad_vertex_p3(1),
                grad_vertex_p3(2),
                grad_edge_p3(0, 1),
                grad_edge_p3(1, 0),
                grad_edge_p3(1, 2),
                grad_edge_p3(2, 1),
                grad_edge_p3(2, 0),
                grad_edge_p3(0, 2),
                [
                    27.0 * (dl[0][0] * l[1] * l[2]
                        + l[0] * dl[1][0] * l[2]
                        + l[0] * l[1] * dl[2][0]),
                    27.0 * (dl[0][1] * l[1] * l[2]
                        + l[0] * dl[1][1] * l[2]
                        + l[0] * l[1] * dl[2][1]),
                ],
            ],
            _ => unreachable!(),
        }
    }
}

/// Higher-order Lagrange simplex element `P_p` on the reference tetrahedron
/// `{(xi, eta, zeta) >= 0 : xi + eta + zeta <= 1}` for `degree in 1..=3`.
#[derive(Debug, Clone)]
pub struct FeSimplexP3d {
    degree: usize,
    support_points: Vec<Point3>,
}

impl FeSimplexP3d {
    pub fn new(degree: usize) -> Result<Self> {
        let support_points = match degree {
            1 => vec![
                Point3::new(0.0, 0.0, 0.0)?,
                Point3::new(1.0, 0.0, 0.0)?,
                Point3::new(0.0, 1.0, 0.0)?,
                Point3::new(0.0, 0.0, 1.0)?,
            ],
            2 => vec![
                Point3::new(0.0, 0.0, 0.0)?,
                Point3::new(1.0, 0.0, 0.0)?,
                Point3::new(0.0, 1.0, 0.0)?,
                Point3::new(0.0, 0.0, 1.0)?,
                // 6 edge midpoints: (0,1),(1,2),(2,0),(0,3),(1,3),(2,3)
                Point3::new(0.5, 0.0, 0.0)?,
                Point3::new(0.5, 0.5, 0.0)?,
                Point3::new(0.0, 0.5, 0.0)?,
                Point3::new(0.0, 0.0, 0.5)?,
                Point3::new(0.5, 0.0, 0.5)?,
                Point3::new(0.0, 0.5, 0.5)?,
            ],
            3 => {
                let v = [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ];
                let mut pts = Vec::with_capacity(20);
                for c in &v {
                    pts.push(Point3::new(c[0], c[1], c[2])?);
                }
                let edges = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];
                for &(a, b) in &edges {
                    pts.push(Point3::new(
                        (2.0 * v[a][0] + v[b][0]) / 3.0,
                        (2.0 * v[a][1] + v[b][1]) / 3.0,
                        (2.0 * v[a][2] + v[b][2]) / 3.0,
                    )?);
                    pts.push(Point3::new(
                        (v[a][0] + 2.0 * v[b][0]) / 3.0,
                        (v[a][1] + 2.0 * v[b][1]) / 3.0,
                        (v[a][2] + 2.0 * v[b][2]) / 3.0,
                    )?);
                }
                let faces = [(0, 1, 2), (0, 1, 3), (1, 2, 3), (2, 0, 3)];
                for &(a, b, c) in &faces {
                    pts.push(Point3::new(
                        (v[a][0] + v[b][0] + v[c][0]) / 3.0,
                        (v[a][1] + v[b][1] + v[c][1]) / 3.0,
                        (v[a][2] + v[b][2] + v[c][2]) / 3.0,
                    )?);
                }
                pts
            }
            _ => {
                return Err(error(
                    "FeSimplexP3d supports polynomial degrees 1, 2, and 3",
                ))
            }
        };
        Ok(Self {
            degree,
            support_points,
        })
    }

    pub fn degree(&self) -> usize {
        self.degree
    }

    pub fn dof_count(&self) -> usize {
        self.support_points.len()
    }

    pub fn support_points(&self) -> &[Point3] {
        &self.support_points
    }

    pub fn shape_values(&self, p: Point3) -> Vec<f64> {
        let l = [1.0 - p.x - p.y - p.z, p.x, p.y, p.z];
        let edges = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];
        let faces = [(0, 1, 2), (0, 1, 3), (1, 2, 3), (2, 0, 3)];
        match self.degree {
            1 => l.to_vec(),
            2 => {
                let mut out = Vec::with_capacity(10);
                for &li in &l {
                    out.push(li * (2.0 * li - 1.0));
                }
                for &(a, b) in &edges {
                    out.push(4.0 * l[a] * l[b]);
                }
                out
            }
            3 => {
                let mut out = Vec::with_capacity(20);
                for &li in &l {
                    out.push(0.5 * li * (3.0 * li - 1.0) * (3.0 * li - 2.0));
                }
                for &(a, b) in &edges {
                    out.push(4.5 * l[a] * l[b] * (3.0 * l[a] - 1.0));
                    out.push(4.5 * l[a] * l[b] * (3.0 * l[b] - 1.0));
                }
                for &(a, b, c) in &faces {
                    out.push(27.0 * l[a] * l[b] * l[c]);
                }
                out
            }
            _ => unreachable!(),
        }
    }

    pub fn reference_gradients(&self, p: Point3) -> Vec<[f64; 3]> {
        let l = [1.0 - p.x - p.y - p.z, p.x, p.y, p.z];
        let dl = [
            [-1.0, -1.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let edges = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];
        let faces = [(0, 1, 2), (0, 1, 3), (1, 2, 3), (2, 0, 3)];
        match self.degree {
            1 => dl.to_vec(),
            2 => {
                let mut out = Vec::with_capacity(10);
                for i in 0..4 {
                    let f = 4.0 * l[i] - 1.0;
                    out.push([f * dl[i][0], f * dl[i][1], f * dl[i][2]]);
                }
                for &(a, b) in &edges {
                    out.push([
                        4.0 * (dl[a][0] * l[b] + l[a] * dl[b][0]),
                        4.0 * (dl[a][1] * l[b] + l[a] * dl[b][1]),
                        4.0 * (dl[a][2] * l[b] + l[a] * dl[b][2]),
                    ]);
                }
                out
            }
            3 => {
                let mut out = Vec::with_capacity(20);
                for i in 0..4 {
                    let f = 0.5 * (27.0 * l[i] * l[i] - 18.0 * l[i] + 2.0);
                    out.push([f * dl[i][0], f * dl[i][1], f * dl[i][2]]);
                }
                for &(a, b) in &edges {
                    let grad_edge = |i: usize, j: usize| -> [f64; 3] {
                        let df_i = 4.5 * (6.0 * l[i] - 1.0) * l[j];
                        let df_j = 4.5 * l[i] * (3.0 * l[i] - 1.0);
                        [
                            df_i * dl[i][0] + df_j * dl[j][0],
                            df_i * dl[i][1] + df_j * dl[j][1],
                            df_i * dl[i][2] + df_j * dl[j][2],
                        ]
                    };
                    out.push(grad_edge(a, b));
                    out.push(grad_edge(b, a));
                }
                for &(a, b, c) in &faces {
                    out.push([
                        27.0 * (dl[a][0] * l[b] * l[c]
                            + l[a] * dl[b][0] * l[c]
                            + l[a] * l[b] * dl[c][0]),
                        27.0 * (dl[a][1] * l[b] * l[c]
                            + l[a] * dl[b][1] * l[c]
                            + l[a] * l[b] * dl[c][1]),
                        27.0 * (dl[a][2] * l[b] * l[c]
                            + l[a] * dl[b][2] * l[c]
                            + l[a] * l[b] * dl[c][2]),
                    ]);
                }
                out
            }
            _ => unreachable!(),
        }
    }
}

fn edge_key(a: VertexId, b: VertexId) -> (VertexId, VertexId) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

fn hex_face_key(mut face: [VertexId; 4]) -> [VertexId; 4] {
    face.sort();
    face
}

fn bilinear_jacobian(points: &[Point2; 4], p: Point2) -> [[f64; 2]; 2] {
    let [a, b, c, d] = *points;
    [
        [
            (1.0 - p.y) * (b.x - a.x) + p.y * (c.x - d.x),
            (1.0 - p.x) * (d.x - a.x) + p.x * (c.x - b.x),
        ],
        [
            (1.0 - p.y) * (b.y - a.y) + p.y * (c.y - d.y),
            (1.0 - p.x) * (d.y - a.y) + p.x * (c.y - b.y),
        ],
    ]
}

fn bilinear_map_point(points: &[Point2; 4], p: Point2) -> Result<Point2> {
    let [a, b, c, d] = *points;
    let x = a.x + p.x * (b.x - a.x) + p.y * ((d.x - a.x) + p.x * ((c.x - d.x) - (b.x - a.x)));
    let y = a.y + p.x * (b.y - a.y) + p.y * ((d.y - a.y) + p.x * ((c.y - d.y) - (b.y - a.y)));
    Point2::new(x, y)
}

/// Global DoF numbering for scalar `Q_p` (`p >= 1`) on a conforming `QuadMesh`.
#[derive(Debug, Clone)]
pub struct QuadDofHandler {
    fe: FeQ2d,
    dof_count: usize,
    cell_dofs: Vec<Vec<usize>>,
    boundary_dofs: Vec<usize>,
    dof_points: Vec<Point2>,
}

impl QuadDofHandler {
    /// Distribute global `Q_degree` DoFs across vertices, edges, and cells.
    pub fn new(mesh: &QuadMesh, degree: usize) -> Result<Self> {
        let fe = FeQ2d::new(degree)?;
        let m = degree + 1;
        let interior_edge = degree - 1;
        let mut next_dof = mesh.vertices().len();
        let mut dof_points = mesh.vertices().to_vec();

        let boundary_edge_keys: BTreeSet<(VertexId, VertexId)> = mesh
            .boundary_edges()
            .iter()
            .map(|&[a, b]| edge_key(a, b))
            .collect();
        let mut boundary_set: BTreeSet<usize> =
            mesh.boundary_vertices().iter().map(|v| v.0).collect();

        let mut edge_dofs: BTreeMap<(VertexId, VertexId), Vec<usize>> = BTreeMap::new();
        let mut cell_dofs = Vec::with_capacity(mesh.cells().len());

        for cell in mesh.cells() {
            let pts = [
                mesh.vertices()[cell[0].0],
                mesh.vertices()[cell[1].0],
                mesh.vertices()[cell[2].0],
                mesh.vertices()[cell[3].0],
            ];
            let _ = BilinearMap::new(pts)?;
            let mut local = vec![0usize; m * m];
            // 4 corners
            local[0] = cell[0].0;
            local[degree] = cell[1].0;
            local[m * m - 1] = cell[2].0;
            local[degree * m] = cell[3].0;

            // 4 edges: bottom (0->1), right (1->2), top (3->2), left (0->3)
            let edge_specs: [(VertexId, VertexId, Box<dyn Fn(usize) -> usize>); 4] = [
                (cell[0], cell[1], Box::new(move |k| k)),
                (cell[1], cell[2], Box::new(move |k| k * m + degree)),
                (cell[3], cell[2], Box::new(move |k| degree * m + k)),
                (cell[0], cell[3], Box::new(move |k| k * m)),
            ];
            for (start, end, slot_fn) in &edge_specs {
                if interior_edge == 0 {
                    continue;
                }
                let key = edge_key(*start, *end);
                let forward = *start < *end;
                let assigned = edge_dofs.entry(key).or_insert_with(|| {
                    let mut ids = Vec::with_capacity(interior_edge);
                    let pa = mesh.vertices()[key.0 .0];
                    let pb = mesh.vertices()[key.1 .0];
                    for k in 1..degree {
                        let t = fe.basis.nodes()[k];
                        let id = next_dof;
                        next_dof += 1;
                        dof_points.push(Point2 {
                            x: pa.x + t * (pb.x - pa.x),
                            y: pa.y + t * (pb.y - pa.y),
                        });
                        if boundary_edge_keys.contains(&key) {
                            boundary_set.insert(id);
                        }
                        ids.push(id);
                    }
                    ids
                });
                for k in 1..degree {
                    let idx_in_edge = if forward { k - 1 } else { degree - 1 - k };
                    local[slot_fn(k)] = assigned[idx_in_edge];
                }
            }

            // Cell interior DoFs
            for iy in 1..degree {
                for ix in 1..degree {
                    let id = next_dof;
                    next_dof += 1;
                    let ref_pt = Point2::new(fe.basis.nodes()[ix], fe.basis.nodes()[iy])?;
                    dof_points.push(bilinear_map_point(&pts, ref_pt)?);
                    local[iy * m + ix] = id;
                }
            }
            cell_dofs.push(local);
        }

        Ok(Self {
            fe,
            dof_count: next_dof,
            cell_dofs,
            boundary_dofs: boundary_set.into_iter().collect(),
            dof_points,
        })
    }

    pub fn fe(&self) -> &FeQ2d {
        &self.fe
    }

    pub fn dof_count(&self) -> usize {
        self.dof_count
    }

    pub fn cell_dofs(&self, cell: usize) -> Result<&[usize]> {
        self.cell_dofs
            .get(cell)
            .map(Vec::as_slice)
            .ok_or_else(|| error("cell index out of range"))
    }

    pub fn boundary_dofs(&self) -> &[usize] {
        &self.boundary_dofs
    }

    pub fn dof_points(&self) -> &[Point2] {
        &self.dof_points
    }
}

/// Assemble the scalar Poisson stiffness matrix and load vector for `Q_p` on
/// `QuadMesh` using `(p + 1) x (p + 1)` Gauss-Legendre quadrature.
pub fn assemble_poisson_quad_q<F: Fn(Point2) -> f64>(
    mesh: &QuadMesh,
    dofs: &QuadDofHandler,
    source: F,
) -> Result<(CsrMatrix, Vec<f64>)> {
    let n_q = dofs.fe().degree() + 1;
    let q1d = gauss_legendre_1d(n_q)?;
    let nd = dofs.fe().dof_count();
    let mut coo = CooBuilder::new(dofs.dof_count(), dofs.dof_count());
    let mut rhs = vec![0.0; dofs.dof_count()];

    for (c_idx, cell) in mesh.cells().iter().enumerate() {
        let pts = [
            mesh.vertices()[cell[0].0],
            mesh.vertices()[cell[1].0],
            mesh.vertices()[cell[2].0],
            mesh.vertices()[cell[3].0],
        ];
        let _ = BilinearMap::new(pts)?;
        let local_dofs = dofs.cell_dofs(c_idx)?;
        let mut ke = vec![0.0; nd * nd];
        let mut fe_vec = vec![0.0; nd];

        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = Point2::new(qx.point, qy.point)?;
                let phys = bilinear_map_point(&pts, ref_pt)?;
                let j = bilinear_jacobian(&pts, ref_pt);
                let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
                if !det.is_finite() || det <= 0.0 {
                    return Err(error("invalid quadrilateral Jacobian"));
                }
                let jxw = det * qx.weight * qy.weight;
                let vals = dofs.fe().shape_values(ref_pt);
                let rgrads = dofs.fe().reference_gradients(ref_pt);
                let mut pgrads = Vec::with_capacity(nd);
                for g in &rgrads {
                    pgrads.push([
                        (j[1][1] * g[0] - j[1][0] * g[1]) / det,
                        (-j[0][1] * g[0] + j[0][0] * g[1]) / det,
                    ]);
                }
                let f_val = source(phys);
                if !f_val.is_finite() {
                    return Err(error("source function returned nonfinite value"));
                }
                for i in 0..nd {
                    fe_vec[i] += f_val * vals[i] * jxw;
                    for col in 0..nd {
                        ke[i * nd + col] +=
                            (pgrads[i][0] * pgrads[col][0] + pgrads[i][1] * pgrads[col][1]) * jxw;
                    }
                }
            }
        }
        for i in 0..nd {
            rhs[local_dofs[i]] += fe_vec[i];
            for col in 0..nd {
                coo.add(local_dofs[i], local_dofs[col], ke[i * nd + col])?;
            }
        }
    }
    Ok((coo.into_csr()?, rhs))
}

/// Compute `(L2, H1_seminorm)` errors for a `Q_p` solution on `QuadMesh`.
pub fn quad_q_errors<F, G>(
    mesh: &QuadMesh,
    dofs: &QuadDofHandler,
    u: &[f64],
    exact: F,
    exact_grad: G,
) -> Result<(f64, f64)>
where
    F: Fn(Point2) -> f64,
    G: Fn(Point2) -> [f64; 2],
{
    if u.len() != dofs.dof_count() {
        return Err(error("solution vector length does not match DoF count"));
    }
    let q1d = gauss_legendre_1d(dofs.fe().degree() + 2)?;
    let nd = dofs.fe().dof_count();
    let mut l2_sq = 0.0;
    let mut h1_sq = 0.0;
    for (c_idx, cell) in mesh.cells().iter().enumerate() {
        let pts = [
            mesh.vertices()[cell[0].0],
            mesh.vertices()[cell[1].0],
            mesh.vertices()[cell[2].0],
            mesh.vertices()[cell[3].0],
        ];
        let local_dofs = dofs.cell_dofs(c_idx)?;
        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = Point2::new(qx.point, qy.point)?;
                let phys = bilinear_map_point(&pts, ref_pt)?;
                let j = bilinear_jacobian(&pts, ref_pt);
                let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
                let jxw = det * qx.weight * qy.weight;
                let vals = dofs.fe().shape_values(ref_pt);
                let rgrads = dofs.fe().reference_gradients(ref_pt);
                let mut uh = 0.0;
                let mut gh = [0.0; 2];
                for i in 0..nd {
                    let ui = u[local_dofs[i]];
                    uh += ui * vals[i];
                    gh[0] += ui * (j[1][1] * rgrads[i][0] - j[1][0] * rgrads[i][1]) / det;
                    gh[1] += ui * (-j[0][1] * rgrads[i][0] + j[0][0] * rgrads[i][1]) / det;
                }
                let du = uh - exact(phys);
                let eg = exact_grad(phys);
                let dg0 = gh[0] - eg[0];
                let dg1 = gh[1] - eg[1];
                l2_sq += du * du * jxw;
                h1_sq += (dg0 * dg0 + dg1 * dg1) * jxw;
            }
        }
    }
    Ok((l2_sq.sqrt(), h1_sq.sqrt()))
}

fn tet_face_key(mut face: [VertexId; 3]) -> [VertexId; 3] {
    face.sort();
    face
}

/// Global DoF numbering for scalar `P_p` (`p in 1..=3`) on a conforming `TetMesh`.
#[derive(Debug, Clone)]
pub struct TetDofHandler {
    fe: FeSimplexP3d,
    dof_count: usize,
    cell_dofs: Vec<Vec<usize>>,
    boundary_dofs: Vec<usize>,
    dof_points: Vec<Point3>,
}

impl TetDofHandler {
    /// Distribute global `P_degree` (`1..=3`) DoFs across vertices, edges, and
    /// faces of a 3D `TetMesh`.
    pub fn new(mesh: &TetMesh, degree: usize) -> Result<Self> {
        let fe = FeSimplexP3d::new(degree)?;
        let interior_edge = degree - 1;
        let mut next_dof = mesh.vertices().len();
        let mut dof_points = mesh.vertices().to_vec();

        let mut boundary_edge_keys: BTreeSet<(VertexId, VertexId)> = BTreeSet::new();
        let mut boundary_face_keys: BTreeSet<[VertexId; 3]> = BTreeSet::new();
        for &face in mesh.boundary_faces() {
            boundary_face_keys.insert(tet_face_key(face));
            boundary_edge_keys.insert(edge_key(face[0], face[1]));
            boundary_edge_keys.insert(edge_key(face[1], face[2]));
            boundary_edge_keys.insert(edge_key(face[2], face[0]));
        }
        let mut boundary_set: BTreeSet<usize> =
            mesh.boundary_vertices().iter().map(|v| v.0).collect();

        let mut edge_dofs: BTreeMap<(VertexId, VertexId), Vec<usize>> = BTreeMap::new();
        let mut face_dofs: BTreeMap<[VertexId; 3], usize> = BTreeMap::new();
        let mut cell_dofs = Vec::with_capacity(mesh.cells().len());

        let local_edges = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];
        let local_faces = [(0, 1, 2), (0, 1, 3), (1, 2, 3), (2, 0, 3)];

        for cell in mesh.cells() {
            let pts = [
                mesh.vertices()[cell[0].0],
                mesh.vertices()[cell[1].0],
                mesh.vertices()[cell[2].0],
                mesh.vertices()[cell[3].0],
            ];
            let _ = AffineTet::new(pts)?;
            let mut local = vec![cell[0].0, cell[1].0, cell[2].0, cell[3].0];

            if interior_edge > 0 {
                for &(ea, eb) in &local_edges {
                    let start = cell[ea];
                    let end = cell[eb];
                    let key = edge_key(start, end);
                    let forward = start < end;
                    let assigned = edge_dofs.entry(key).or_insert_with(|| {
                        let mut ids = Vec::with_capacity(interior_edge);
                        let pa = mesh.vertices()[key.0 .0];
                        let pb = mesh.vertices()[key.1 .0];
                        for k in 1..degree {
                            let t = k as f64 / degree as f64;
                            let id = next_dof;
                            next_dof += 1;
                            dof_points.push(Point3 {
                                x: pa.x + t * (pb.x - pa.x),
                                y: pa.y + t * (pb.y - pa.y),
                                z: pa.z + t * (pb.z - pa.z),
                            });
                            if boundary_edge_keys.contains(&key) {
                                boundary_set.insert(id);
                            }
                            ids.push(id);
                        }
                        ids
                    });
                    for k in 0..interior_edge {
                        let idx = if forward { k } else { interior_edge - 1 - k };
                        local.push(assigned[idx]);
                    }
                }
            }

            if degree == 3 {
                for &(fa, fb, fc) in &local_faces {
                    let fkey = tet_face_key([cell[fa], cell[fb], cell[fc]]);
                    let id = *face_dofs.entry(fkey).or_insert_with(|| {
                        let p0 = mesh.vertices()[fkey[0].0];
                        let p1 = mesh.vertices()[fkey[1].0];
                        let p2 = mesh.vertices()[fkey[2].0];
                        let id = next_dof;
                        next_dof += 1;
                        dof_points.push(Point3 {
                            x: (p0.x + p1.x + p2.x) / 3.0,
                            y: (p0.y + p1.y + p2.y) / 3.0,
                            z: (p0.z + p1.z + p2.z) / 3.0,
                        });
                        if boundary_face_keys.contains(&fkey) {
                            boundary_set.insert(id);
                        }
                        id
                    });
                    local.push(id);
                }
            }
            cell_dofs.push(local);
        }

        Ok(Self {
            fe,
            dof_count: next_dof,
            cell_dofs,
            boundary_dofs: boundary_set.into_iter().collect(),
            dof_points,
        })
    }

    pub fn fe(&self) -> &FeSimplexP3d {
        &self.fe
    }

    pub fn dof_count(&self) -> usize {
        self.dof_count
    }

    pub fn cell_dofs(&self, cell: usize) -> Result<&[usize]> {
        self.cell_dofs
            .get(cell)
            .map(Vec::as_slice)
            .ok_or_else(|| error("cell index out of range"))
    }

    pub fn boundary_dofs(&self) -> &[usize] {
        &self.boundary_dofs
    }

    pub fn dof_points(&self) -> &[Point3] {
        &self.dof_points
    }
}

/// Assemble the scalar Poisson stiffness matrix and load vector for `P_p`
/// (`p in 1..=3`) on `TetMesh` using 3D Duffy-mapped Gauss-Legendre quadrature.
pub fn assemble_poisson_tet_p<F: Fn(Point3) -> f64>(
    mesh: &TetMesh,
    dofs: &TetDofHandler,
    source: F,
) -> Result<(CsrMatrix, Vec<f64>)> {
    let q1d = gauss_legendre_1d(dofs.fe().degree() + 2)?;
    let nd = dofs.fe().dof_count();
    let mut coo = CooBuilder::new(dofs.dof_count(), dofs.dof_count());
    let mut rhs = vec![0.0; dofs.dof_count()];

    for (c_idx, cell) in mesh.cells().iter().enumerate() {
        let pts = [
            mesh.vertices()[cell[0].0],
            mesh.vertices()[cell[1].0],
            mesh.vertices()[cell[2].0],
            mesh.vertices()[cell[3].0],
        ];
        let _ = AffineTet::new(pts)?;
        let c0 = [
            pts[1].x - pts[0].x,
            pts[1].y - pts[0].y,
            pts[1].z - pts[0].z,
        ];
        let c1 = [
            pts[2].x - pts[0].x,
            pts[2].y - pts[0].y,
            pts[2].z - pts[0].z,
        ];
        let c2 = [
            pts[3].x - pts[0].x,
            pts[3].y - pts[0].y,
            pts[3].z - pts[0].z,
        ];
        let cof0 = hex_cross(c1, c2);
        let cof1 = hex_cross(c2, c0);
        let cof2 = hex_cross(c0, c1);
        let det = hex_dot(c0, cof0);
        if !det.is_finite() || det <= 0.0 {
            return Err(error("invalid tetrahedral Jacobian"));
        }
        let local_dofs = dofs.cell_dofs(c_idx)?;
        let mut ke = vec![0.0; nd * nd];
        let mut fe_vec = vec![0.0; nd];

        for qs in &q1d {
            let s = qs.point;
            let om_s = 1.0 - s;
            for qt in &q1d {
                let t = qt.point;
                let om_t = 1.0 - t;
                for qr in &q1d {
                    let r = qr.point;
                    // 3D Duffy map: (xi, eta, zeta) = (s, (1-s)t, (1-s)(1-t)r)
                    let xi = s;
                    let eta = om_s * t;
                    let zeta = om_s * om_t * r;
                    let ref_pt = Point3::new(xi, eta, zeta)?;
                    let phys = Point3::new(
                        pts[0].x + c0[0] * xi + c1[0] * eta + c2[0] * zeta,
                        pts[0].y + c0[1] * xi + c1[1] * eta + c2[1] * zeta,
                        pts[0].z + c0[2] * xi + c1[2] * eta + c2[2] * zeta,
                    )?;
                    let jxw = det * om_s * om_s * om_t * qs.weight * qt.weight * qr.weight;
                    let vals = dofs.fe().shape_values(ref_pt);
                    let rgrads = dofs.fe().reference_gradients(ref_pt);
                    let mut pgrads = Vec::with_capacity(nd);
                    for g in &rgrads {
                        pgrads.push([
                            (g[0] * cof0[0] + g[1] * cof1[0] + g[2] * cof2[0]) / det,
                            (g[0] * cof0[1] + g[1] * cof1[1] + g[2] * cof2[1]) / det,
                            (g[0] * cof0[2] + g[1] * cof1[2] + g[2] * cof2[2]) / det,
                        ]);
                    }
                    let f_val = source(phys);
                    if !f_val.is_finite() {
                        return Err(error("source function returned nonfinite value"));
                    }
                    for i in 0..nd {
                        fe_vec[i] += f_val * vals[i] * jxw;
                        for col in 0..nd {
                            ke[i * nd + col] += hex_dot(pgrads[i], pgrads[col]) * jxw;
                        }
                    }
                }
            }
        }
        for i in 0..nd {
            rhs[local_dofs[i]] += fe_vec[i];
            for col in 0..nd {
                coo.add(local_dofs[i], local_dofs[col], ke[i * nd + col])?;
            }
        }
    }
    Ok((coo.into_csr()?, rhs))
}

/// Compute `(L2, H1_seminorm)` errors for a `P_p` solution on `TetMesh`.
pub fn tet_p_errors<F, G>(
    mesh: &TetMesh,
    dofs: &TetDofHandler,
    u: &[f64],
    exact: F,
    exact_grad: G,
) -> Result<(f64, f64)>
where
    F: Fn(Point3) -> f64,
    G: Fn(Point3) -> [f64; 3],
{
    if u.len() != dofs.dof_count() {
        return Err(error("solution vector length does not match DoF count"));
    }
    let q1d = gauss_legendre_1d(dofs.fe().degree() + 3)?;
    let nd = dofs.fe().dof_count();
    let mut l2_sq = 0.0;
    let mut h1_sq = 0.0;

    for (c_idx, cell) in mesh.cells().iter().enumerate() {
        let pts = [
            mesh.vertices()[cell[0].0],
            mesh.vertices()[cell[1].0],
            mesh.vertices()[cell[2].0],
            mesh.vertices()[cell[3].0],
        ];
        let c0 = [
            pts[1].x - pts[0].x,
            pts[1].y - pts[0].y,
            pts[1].z - pts[0].z,
        ];
        let c1 = [
            pts[2].x - pts[0].x,
            pts[2].y - pts[0].y,
            pts[2].z - pts[0].z,
        ];
        let c2 = [
            pts[3].x - pts[0].x,
            pts[3].y - pts[0].y,
            pts[3].z - pts[0].z,
        ];
        let cof0 = hex_cross(c1, c2);
        let cof1 = hex_cross(c2, c0);
        let cof2 = hex_cross(c0, c1);
        let det = hex_dot(c0, cof0);
        let local_dofs = dofs.cell_dofs(c_idx)?;

        for qs in &q1d {
            let s = qs.point;
            let om_s = 1.0 - s;
            for qt in &q1d {
                let t = qt.point;
                let om_t = 1.0 - t;
                for qr in &q1d {
                    let r = qr.point;
                    let xi = s;
                    let eta = om_s * t;
                    let zeta = om_s * om_t * r;
                    let ref_pt = Point3::new(xi, eta, zeta)?;
                    let phys = Point3::new(
                        pts[0].x + c0[0] * xi + c1[0] * eta + c2[0] * zeta,
                        pts[0].y + c0[1] * xi + c1[1] * eta + c2[1] * zeta,
                        pts[0].z + c0[2] * xi + c1[2] * eta + c2[2] * zeta,
                    )?;
                    let jxw = det * om_s * om_s * om_t * qs.weight * qt.weight * qr.weight;
                    let vals = dofs.fe().shape_values(ref_pt);
                    let rgrads = dofs.fe().reference_gradients(ref_pt);
                    let mut uh = 0.0;
                    let mut rg = [0.0; 3];
                    for i in 0..nd {
                        let ui = u[local_dofs[i]];
                        uh += ui * vals[i];
                        rg[0] += ui * rgrads[i][0];
                        rg[1] += ui * rgrads[i][1];
                        rg[2] += ui * rgrads[i][2];
                    }
                    let gh = [
                        (rg[0] * cof0[0] + rg[1] * cof1[0] + rg[2] * cof2[0]) / det,
                        (rg[0] * cof0[1] + rg[1] * cof1[1] + rg[2] * cof2[1]) / det,
                        (rg[0] * cof0[2] + rg[1] * cof1[2] + rg[2] * cof2[2]) / det,
                    ];
                    let du = uh - exact(phys);
                    let eg = exact_grad(phys);
                    let dg = [gh[0] - eg[0], gh[1] - eg[1], gh[2] - eg[2]];
                    l2_sq += du * du * jxw;
                    h1_sq += hex_dot(dg, dg) * jxw;
                }
            }
        }
    }
    Ok((l2_sq.sqrt(), h1_sq.sqrt()))
}

fn hex_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn hex_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Global DoF numbering for scalar `Q_p` (`p >= 1`) on a conforming `HexMesh`.
#[derive(Debug, Clone)]
pub struct HexDofHandler {
    fe: FeQ3d,
    dof_count: usize,
    cell_dofs: Vec<Vec<usize>>,
    boundary_dofs: Vec<usize>,
    dof_points: Vec<Point3>,
}

impl HexDofHandler {
    /// Distribute global `Q_degree` DoFs across vertices, edges, faces, and
    /// hex interiors with automatic edge and 2D face orientation alignment.
    pub fn new(mesh: &HexMesh, degree: usize) -> Result<Self> {
        let fe = FeQ3d::new(degree)?;
        let m = degree + 1;
        let p = degree;
        let mut next_dof = mesh.vertices().len();
        let mut dof_points = mesh.vertices().to_vec();

        let mut boundary_edge_keys: BTreeSet<(VertexId, VertexId)> = BTreeSet::new();
        for &face in mesh.boundary_faces() {
            for i in 0..4 {
                boundary_edge_keys.insert(edge_key(face[i], face[(i + 1) % 4]));
            }
        }
        let boundary_face_keys: BTreeSet<[VertexId; 4]> = mesh
            .boundary_faces()
            .iter()
            .copied()
            .map(hex_face_key)
            .collect();
        let mut boundary_set: BTreeSet<usize> =
            mesh.boundary_vertices().iter().map(|v| v.0).collect();

        let mut edge_dofs: BTreeMap<(VertexId, VertexId), Vec<usize>> = BTreeMap::new();
        let mut face_dofs: BTreeMap<[VertexId; 4], ([VertexId; 4], Vec<usize>)> = BTreeMap::new();
        let mut cell_dofs = Vec::with_capacity(mesh.cells().len());

        let corner_coords: [(usize, usize, usize); 8] = [
            (0, 0, 0),
            (p, 0, 0),
            (p, p, 0),
            (0, p, 0),
            (0, 0, p),
            (p, 0, p),
            (p, p, p),
            (0, p, p),
        ];
        let lex = |ix: usize, iy: usize, iz: usize| (iz * m + iy) * m + ix;

        for cell in mesh.cells() {
            let pts = cell.map(|v| mesh.vertices()[v.0]);
            let map = TrilinearHex::new(pts)?;
            let mut local = vec![0usize; m * m * m];

            // 8 corners
            for (c_local, &(ix, iy, iz)) in corner_coords.iter().enumerate() {
                local[lex(ix, iy, iz)] = cell[c_local].0;
            }

            // 12 edges
            if p > 1 {
                for &[ea, eb] in HEX_EDGE_VERTICES.iter() {
                    let va = cell[ea];
                    let vb = cell[eb];
                    let key = edge_key(va, vb);
                    let forward = va < vb;
                    let assigned = edge_dofs.entry(key).or_insert_with(|| {
                        let mut ids = Vec::with_capacity(p - 1);
                        let pa = mesh.vertices()[key.0 .0];
                        let pb = mesh.vertices()[key.1 .0];
                        for k in 1..p {
                            let t = fe.basis.nodes()[k];
                            let id = next_dof;
                            next_dof += 1;
                            dof_points.push(Point3 {
                                x: pa.x + t * (pb.x - pa.x),
                                y: pa.y + t * (pb.y - pa.y),
                                z: pa.z + t * (pb.z - pa.z),
                            });
                            if boundary_edge_keys.contains(&key) {
                                boundary_set.insert(id);
                            }
                            ids.push(id);
                        }
                        ids
                    });
                    let (ax, ay, az) = corner_coords[ea];
                    let (bx, by, bz) = corner_coords[eb];
                    let dx = (bx as isize - ax as isize) / p as isize;
                    let dy = (by as isize - ay as isize) / p as isize;
                    let dz = (bz as isize - az as isize) / p as isize;
                    for k in 1..p {
                        let ix = (ax as isize + dx * k as isize) as usize;
                        let iy = (ay as isize + dy * k as isize) as usize;
                        let iz = (az as isize + dz * k as isize) as usize;
                        let edge_idx = if forward { k - 1 } else { p - 1 - k };
                        local[lex(ix, iy, iz)] = assigned[edge_idx];
                    }
                }

                // 6 faces
                let face_int = p - 1;
                let ref_square_corners: [(isize, isize); 4] = [
                    (0, 0),
                    (p as isize, 0),
                    (p as isize, p as isize),
                    (0, p as isize),
                ];
                for local_face in HEX_FACE_VERTICES.iter() {
                    let cyclic = [
                        cell[local_face[0]],
                        cell[local_face[1]],
                        cell[local_face[2]],
                        cell[local_face[3]],
                    ];
                    let fkey = hex_face_key(cyclic);
                    let (ref_cyclic, assigned) = face_dofs.entry(fkey).or_insert_with(|| {
                        let mut ids = Vec::with_capacity(face_int * face_int);
                        let fc_pts = cyclic.map(|v| mesh.vertices()[v.0]);
                        for b in 1..p {
                            let tb = fe.basis.nodes()[b];
                            for a in 1..p {
                                let ta = fe.basis.nodes()[a];
                                let w0 = (1.0 - ta) * (1.0 - tb);
                                let w1 = ta * (1.0 - tb);
                                let w2 = ta * tb;
                                let w3 = (1.0 - ta) * tb;
                                let id = next_dof;
                                next_dof += 1;
                                dof_points.push(Point3 {
                                    x: w0 * fc_pts[0].x
                                        + w1 * fc_pts[1].x
                                        + w2 * fc_pts[2].x
                                        + w3 * fc_pts[3].x,
                                    y: w0 * fc_pts[0].y
                                        + w1 * fc_pts[1].y
                                        + w2 * fc_pts[2].y
                                        + w3 * fc_pts[3].y,
                                    z: w0 * fc_pts[0].z
                                        + w1 * fc_pts[1].z
                                        + w2 * fc_pts[2].z
                                        + w3 * fc_pts[3].z,
                                });
                                if boundary_face_keys.contains(&fkey) {
                                    boundary_set.insert(id);
                                }
                                ids.push(id);
                            }
                        }
                        (cyclic, ids)
                    });

                    // Map local face (a, b) into ref_cyclic's integer frame.
                    let mut perm = [0usize; 4];
                    for (slot, &v) in cyclic.iter().enumerate() {
                        perm[slot] = ref_cyclic
                            .iter()
                            .position(|&rv| rv == v)
                            .ok_or_else(|| error("inconsistent hex face vertices"))?;
                    }
                    let q0 = ref_square_corners[perm[0]];
                    let q1 = ref_square_corners[perm[1]];
                    let q3 = ref_square_corners[perm[3]];
                    let da_r = ((q1.0 - q0.0) / p as isize, (q1.1 - q0.1) / p as isize);
                    let db_r = ((q3.0 - q0.0) / p as isize, (q3.1 - q0.1) / p as isize);

                    let c0 = corner_coords[local_face[0]];
                    let c1 = corner_coords[local_face[1]];
                    let c3 = corner_coords[local_face[3]];
                    let da_c = (
                        (c1.0 as isize - c0.0 as isize) / p as isize,
                        (c1.1 as isize - c0.1 as isize) / p as isize,
                        (c1.2 as isize - c0.2 as isize) / p as isize,
                    );
                    let db_c = (
                        (c3.0 as isize - c0.0 as isize) / p as isize,
                        (c3.1 as isize - c0.1 as isize) / p as isize,
                        (c3.2 as isize - c0.2 as isize) / p as isize,
                    );

                    for b in 1..p {
                        for a in 1..p {
                            let ra = (q0.0 + a as isize * da_r.0 + b as isize * db_r.0) as usize;
                            let rb = (q0.1 + a as isize * da_r.1 + b as isize * db_r.1) as usize;
                            let ix = (c0.0 as isize + a as isize * da_c.0 + b as isize * db_c.0)
                                as usize;
                            let iy = (c0.1 as isize + a as isize * da_c.1 + b as isize * db_c.1)
                                as usize;
                            let iz = (c0.2 as isize + a as isize * da_c.2 + b as isize * db_c.2)
                                as usize;
                            local[lex(ix, iy, iz)] = assigned[(rb - 1) * face_int + (ra - 1)];
                        }
                    }
                }

                // Cell interior DoFs
                for iz in 1..p {
                    for iy in 1..p {
                        for ix in 1..p {
                            let id = next_dof;
                            next_dof += 1;
                            let ref_pt = Point3::new(
                                fe.basis.nodes()[ix],
                                fe.basis.nodes()[iy],
                                fe.basis.nodes()[iz],
                            )?;
                            dof_points.push(map.map(ref_pt)?);
                            local[lex(ix, iy, iz)] = id;
                        }
                    }
                }
            }
            cell_dofs.push(local);
        }

        Ok(Self {
            fe,
            dof_count: next_dof,
            cell_dofs,
            boundary_dofs: boundary_set.into_iter().collect(),
            dof_points,
        })
    }

    pub fn fe(&self) -> &FeQ3d {
        &self.fe
    }

    pub fn dof_count(&self) -> usize {
        self.dof_count
    }

    pub fn cell_dofs(&self, cell: usize) -> Result<&[usize]> {
        self.cell_dofs
            .get(cell)
            .map(Vec::as_slice)
            .ok_or_else(|| error("cell index out of range"))
    }

    pub fn boundary_dofs(&self) -> &[usize] {
        &self.boundary_dofs
    }

    pub fn dof_points(&self) -> &[Point3] {
        &self.dof_points
    }
}

/// Assemble the scalar Poisson stiffness matrix and load vector for `Q_p` on
/// `HexMesh` using `(p + 1)^3` Gauss-Legendre quadrature.
pub fn assemble_poisson_hex_q<F: Fn(Point3) -> f64>(
    mesh: &HexMesh,
    dofs: &HexDofHandler,
    source: F,
) -> Result<(CsrMatrix, Vec<f64>)> {
    let q1d = gauss_legendre_1d(dofs.fe().degree() + 1)?;
    let nd = dofs.fe().dof_count();
    let mut coo = CooBuilder::new(dofs.dof_count(), dofs.dof_count());
    let mut rhs = vec![0.0; dofs.dof_count()];

    for (c_idx, cell) in mesh.cells().iter().enumerate() {
        let map = TrilinearHex::new(cell.map(|v| mesh.vertices()[v.0]))?;
        let local_dofs = dofs.cell_dofs(c_idx)?;
        let mut ke = vec![0.0; nd * nd];
        let mut fe_vec = vec![0.0; nd];

        for qz in &q1d {
            for qy in &q1d {
                for qx in &q1d {
                    let ref_pt = Point3::new(qx.point, qy.point, qz.point)?;
                    let phys = map.map(ref_pt)?;
                    let j = map.jacobian(ref_pt)?;
                    let c0 = [j[0][0], j[1][0], j[2][0]];
                    let c1 = [j[0][1], j[1][1], j[2][1]];
                    let c2 = [j[0][2], j[1][2], j[2][2]];
                    let cof0 = hex_cross(c1, c2);
                    let cof1 = hex_cross(c2, c0);
                    let cof2 = hex_cross(c0, c1);
                    let det = hex_dot(c0, cof0);
                    if !det.is_finite() || det <= 0.0 {
                        return Err(error("invalid hexahedral Jacobian"));
                    }
                    let jxw = det * qx.weight * qy.weight * qz.weight;
                    let vals = dofs.fe().shape_values(ref_pt);
                    let rgrads = dofs.fe().reference_gradients(ref_pt);
                    let mut pgrads = Vec::with_capacity(nd);
                    for g in &rgrads {
                        pgrads.push([
                            (g[0] * cof0[0] + g[1] * cof1[0] + g[2] * cof2[0]) / det,
                            (g[0] * cof0[1] + g[1] * cof1[1] + g[2] * cof2[1]) / det,
                            (g[0] * cof0[2] + g[1] * cof1[2] + g[2] * cof2[2]) / det,
                        ]);
                    }
                    let f_val = source(phys);
                    if !f_val.is_finite() {
                        return Err(error("source function returned nonfinite value"));
                    }
                    for i in 0..nd {
                        fe_vec[i] += f_val * vals[i] * jxw;
                        for col in 0..nd {
                            ke[i * nd + col] += hex_dot(pgrads[i], pgrads[col]) * jxw;
                        }
                    }
                }
            }
        }
        for i in 0..nd {
            rhs[local_dofs[i]] += fe_vec[i];
            for col in 0..nd {
                coo.add(local_dofs[i], local_dofs[col], ke[i * nd + col])?;
            }
        }
    }
    Ok((coo.into_csr()?, rhs))
}

/// Compute `(L2, H1_seminorm)` errors for a `Q_p` solution on `HexMesh`.
pub fn hex_q_errors<F, G>(
    mesh: &HexMesh,
    dofs: &HexDofHandler,
    u: &[f64],
    exact: F,
    exact_grad: G,
) -> Result<(f64, f64)>
where
    F: Fn(Point3) -> f64,
    G: Fn(Point3) -> [f64; 3],
{
    if u.len() != dofs.dof_count() {
        return Err(error("solution vector length does not match DoF count"));
    }
    let q1d = gauss_legendre_1d(dofs.fe().degree() + 2)?;
    let nd = dofs.fe().dof_count();
    let mut l2_sq = 0.0;
    let mut h1_sq = 0.0;

    for (c_idx, cell) in mesh.cells().iter().enumerate() {
        let map = TrilinearHex::new(cell.map(|v| mesh.vertices()[v.0]))?;
        let local_dofs = dofs.cell_dofs(c_idx)?;
        for qz in &q1d {
            for qy in &q1d {
                for qx in &q1d {
                    let ref_pt = Point3::new(qx.point, qy.point, qz.point)?;
                    let phys = map.map(ref_pt)?;
                    let j = map.jacobian(ref_pt)?;
                    let c0 = [j[0][0], j[1][0], j[2][0]];
                    let c1 = [j[0][1], j[1][1], j[2][1]];
                    let c2 = [j[0][2], j[1][2], j[2][2]];
                    let cof0 = hex_cross(c1, c2);
                    let cof1 = hex_cross(c2, c0);
                    let cof2 = hex_cross(c0, c1);
                    let det = hex_dot(c0, cof0);
                    let jxw = det * qx.weight * qy.weight * qz.weight;
                    let vals = dofs.fe().shape_values(ref_pt);
                    let rgrads = dofs.fe().reference_gradients(ref_pt);
                    let mut uh = 0.0;
                    let mut rg = [0.0; 3];
                    for i in 0..nd {
                        let ui = u[local_dofs[i]];
                        uh += ui * vals[i];
                        rg[0] += ui * rgrads[i][0];
                        rg[1] += ui * rgrads[i][1];
                        rg[2] += ui * rgrads[i][2];
                    }
                    let gh = [
                        (rg[0] * cof0[0] + rg[1] * cof1[0] + rg[2] * cof2[0]) / det,
                        (rg[0] * cof0[1] + rg[1] * cof1[1] + rg[2] * cof2[1]) / det,
                        (rg[0] * cof0[2] + rg[1] * cof1[2] + rg[2] * cof2[2]) / det,
                    ];
                    let du = uh - exact(phys);
                    let eg = exact_grad(phys);
                    let dg = [gh[0] - eg[0], gh[1] - eg[1], gh[2] - eg[2]];
                    l2_sq += du * du * jxw;
                    h1_sq += hex_dot(dg, dg) * jxw;
                }
            }
        }
    }
    Ok((l2_sq.sqrt(), h1_sq.sqrt()))
}

/// Global DoF numbering for scalar `P_p` (`p in 1..=3`) on a conforming `Mesh2`.
#[derive(Debug, Clone)]
pub struct TriangleDofHandler {
    fe: FeSimplexP2d,
    dof_count: usize,
    cell_dofs: Vec<Vec<usize>>,
    boundary_dofs: Vec<usize>,
    dof_points: Vec<Point2>,
}

impl TriangleDofHandler {
    /// Distribute global `P_degree` (`1..=3`) DoFs on a 2D triangular `Mesh2`.
    pub fn new(mesh: &Mesh2, degree: usize) -> Result<Self> {
        let fe = FeSimplexP2d::new(degree)?;
        let interior_edge = degree - 1;
        let mut next_dof = mesh.vertices().len();
        let mut dof_points = mesh.vertices().to_vec();

        let boundary_edge_keys: BTreeSet<(VertexId, VertexId)> = mesh
            .boundary_edges()
            .iter()
            .map(|&[a, b]| edge_key(a, b))
            .collect();
        let mut boundary_set: BTreeSet<usize> =
            mesh.boundary_vertices().iter().map(|v| v.0).collect();

        let mut edge_dofs: BTreeMap<(VertexId, VertexId), Vec<usize>> = BTreeMap::new();
        let mut cell_dofs = Vec::with_capacity(mesh.cells().len());

        for cell in mesh.cells() {
            let pts = [
                mesh.vertices()[cell[0].0],
                mesh.vertices()[cell[1].0],
                mesh.vertices()[cell[2].0],
            ];
            let _ = AffineTriangle::new(pts)?;
            let mut local = vec![cell[0].0, cell[1].0, cell[2].0];

            if interior_edge > 0 {
                let local_edges = [(cell[0], cell[1]), (cell[1], cell[2]), (cell[2], cell[0])];
                for &(start, end) in &local_edges {
                    let key = edge_key(start, end);
                    let forward = start < end;
                    let assigned = edge_dofs.entry(key).or_insert_with(|| {
                        let mut ids = Vec::with_capacity(interior_edge);
                        let pa = mesh.vertices()[key.0 .0];
                        let pb = mesh.vertices()[key.1 .0];
                        for k in 1..degree {
                            let t = k as f64 / degree as f64;
                            let id = next_dof;
                            next_dof += 1;
                            dof_points.push(Point2 {
                                x: pa.x + t * (pb.x - pa.x),
                                y: pa.y + t * (pb.y - pa.y),
                            });
                            if boundary_edge_keys.contains(&key) {
                                boundary_set.insert(id);
                            }
                            ids.push(id);
                        }
                        ids
                    });
                    for k in 0..interior_edge {
                        let idx = if forward { k } else { interior_edge - 1 - k };
                        local.push(assigned[idx]);
                    }
                }
            }

            if degree == 3 {
                let id = next_dof;
                next_dof += 1;
                dof_points.push(Point2 {
                    x: (pts[0].x + pts[1].x + pts[2].x) / 3.0,
                    y: (pts[0].y + pts[1].y + pts[2].y) / 3.0,
                });
                local.push(id);
            }
            cell_dofs.push(local);
        }

        Ok(Self {
            fe,
            dof_count: next_dof,
            cell_dofs,
            boundary_dofs: boundary_set.into_iter().collect(),
            dof_points,
        })
    }

    pub fn fe(&self) -> &FeSimplexP2d {
        &self.fe
    }

    pub fn dof_count(&self) -> usize {
        self.dof_count
    }

    pub fn cell_dofs(&self, cell: usize) -> Result<&[usize]> {
        self.cell_dofs
            .get(cell)
            .map(Vec::as_slice)
            .ok_or_else(|| error("cell index out of range"))
    }

    pub fn boundary_dofs(&self) -> &[usize] {
        &self.boundary_dofs
    }

    pub fn dof_points(&self) -> &[Point2] {
        &self.dof_points
    }
}

/// Assemble the scalar Poisson stiffness matrix and load vector for `P_p`
/// (`p in 1..=3`) on `Mesh2` using Duffy-mapped Gauss-Legendre quadrature.
pub fn assemble_poisson_tri_p<F: Fn(Point2) -> f64>(
    mesh: &Mesh2,
    dofs: &TriangleDofHandler,
    source: F,
) -> Result<(CsrMatrix, Vec<f64>)> {
    let q1d = gauss_legendre_1d(dofs.fe().degree() + 2)?;
    let nd = dofs.fe().dof_count();
    let mut coo = CooBuilder::new(dofs.dof_count(), dofs.dof_count());
    let mut rhs = vec![0.0; dofs.dof_count()];

    for (c_idx, cell) in mesh.cells().iter().enumerate() {
        let pts = [
            mesh.vertices()[cell[0].0],
            mesh.vertices()[cell[1].0],
            mesh.vertices()[cell[2].0],
        ];
        let _ = AffineTriangle::new(pts)?;
        let j00 = pts[1].x - pts[0].x;
        let j01 = pts[2].x - pts[0].x;
        let j10 = pts[1].y - pts[0].y;
        let j11 = pts[2].y - pts[0].y;
        let det = j00 * j11 - j01 * j10;
        if !det.is_finite() || det <= 0.0 {
            return Err(error("invalid triangle Jacobian"));
        }
        let local_dofs = dofs.cell_dofs(c_idx)?;
        let mut ke = vec![0.0; nd * nd];
        let mut fe_vec = vec![0.0; nd];

        for qs in &q1d {
            let s = qs.point;
            for qt in &q1d {
                let t = qt.point;
                // Duffy map: (xi, eta) = (s, (1 - s) * t), Jacobian = (1 - s).
                let xi = s;
                let eta = (1.0 - s) * t;
                let ref_pt = Point2::new(xi, eta)?;
                let phys = Point2::new(
                    pts[0].x + j00 * xi + j01 * eta,
                    pts[0].y + j10 * xi + j11 * eta,
                )?;
                let jxw = det * (1.0 - s) * qs.weight * qt.weight;
                let vals = dofs.fe().shape_values(ref_pt);
                let rgrads = dofs.fe().reference_gradients(ref_pt);
                let mut pgrads = Vec::with_capacity(nd);
                for g in &rgrads {
                    pgrads.push([
                        (j11 * g[0] - j10 * g[1]) / det,
                        (-j01 * g[0] + j00 * g[1]) / det,
                    ]);
                }
                let f_val = source(phys);
                if !f_val.is_finite() {
                    return Err(error("source function returned nonfinite value"));
                }
                for i in 0..nd {
                    fe_vec[i] += f_val * vals[i] * jxw;
                    for col in 0..nd {
                        ke[i * nd + col] +=
                            (pgrads[i][0] * pgrads[col][0] + pgrads[i][1] * pgrads[col][1]) * jxw;
                    }
                }
            }
        }
        for i in 0..nd {
            rhs[local_dofs[i]] += fe_vec[i];
            for col in 0..nd {
                coo.add(local_dofs[i], local_dofs[col], ke[i * nd + col])?;
            }
        }
    }
    Ok((coo.into_csr()?, rhs))
}

/// Compute `(L2, H1_seminorm)` errors for a `P_p` solution on `Mesh2`.
pub fn tri_p_errors<F, G>(
    mesh: &Mesh2,
    dofs: &TriangleDofHandler,
    u: &[f64],
    exact: F,
    exact_grad: G,
) -> Result<(f64, f64)>
where
    F: Fn(Point2) -> f64,
    G: Fn(Point2) -> [f64; 2],
{
    if u.len() != dofs.dof_count() {
        return Err(error("solution vector length does not match DoF count"));
    }
    let q1d = gauss_legendre_1d(dofs.fe().degree() + 3)?;
    let nd = dofs.fe().dof_count();
    let mut l2_sq = 0.0;
    let mut h1_sq = 0.0;

    for (c_idx, cell) in mesh.cells().iter().enumerate() {
        let pts = [
            mesh.vertices()[cell[0].0],
            mesh.vertices()[cell[1].0],
            mesh.vertices()[cell[2].0],
        ];
        let j00 = pts[1].x - pts[0].x;
        let j01 = pts[2].x - pts[0].x;
        let j10 = pts[1].y - pts[0].y;
        let j11 = pts[2].y - pts[0].y;
        let det = j00 * j11 - j01 * j10;
        let local_dofs = dofs.cell_dofs(c_idx)?;

        for qs in &q1d {
            let s = qs.point;
            for qt in &q1d {
                let t = qt.point;
                let xi = s;
                let eta = (1.0 - s) * t;
                let ref_pt = Point2::new(xi, eta)?;
                let phys = Point2::new(
                    pts[0].x + j00 * xi + j01 * eta,
                    pts[0].y + j10 * xi + j11 * eta,
                )?;
                let jxw = det * (1.0 - s) * qs.weight * qt.weight;
                let vals = dofs.fe().shape_values(ref_pt);
                let rgrads = dofs.fe().reference_gradients(ref_pt);
                let mut uh = 0.0;
                let mut gh = [0.0; 2];
                for i in 0..nd {
                    let ui = u[local_dofs[i]];
                    uh += ui * vals[i];
                    gh[0] += ui * (j11 * rgrads[i][0] - j10 * rgrads[i][1]) / det;
                    gh[1] += ui * (-j01 * rgrads[i][0] + j00 * rgrads[i][1]) / det;
                }
                let du = uh - exact(phys);
                let eg = exact_grad(phys);
                let dg0 = gh[0] - eg[0];
                let dg1 = gh[1] - eg[1];
                l2_sq += du * du * jxw;
                h1_sq += (dg0 * dg0 + dg1 * dg1) * jxw;
            }
        }
    }
    Ok((l2_sq.sqrt(), h1_sq.sqrt()))
}
