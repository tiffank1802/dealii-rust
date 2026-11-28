//! Forward-mode automatic differentiation (`Dual`) and quasi-Newton
//! unconstrained optimization (`BFGS`).
//!
//! Provides:
//! - First-order forward-mode dual numbers ([`Dual`]) with arithmetic
//!   operators and elementary transcendental functions, plus exact
//!   [`gradient_forward`] and [`jacobian_forward`] evaluators.
//! - Damped quasi-Newton [`bfgs_minimize`] using the inverse-Hessian BFGS
//!   update with curvature safeguarding and backtracking Armijo line search,
//!   along with [`bfgs_minimize_ad`] combining forward AD and BFGS.
//!
//! All algorithms are derived and implemented from first principles under
//! ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use std::iter::Sum;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::{error, Result};

const ARMIJO_C1: f64 = 1e-4;
const BFGS_CURVATURE_GUARD: f64 = 1e-14;

/// First-order forward-mode dual number `(value, deriv)` representing `f + f' ε`
/// with `ε² = 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dual {
    pub value: f64,
    pub deriv: f64,
}

impl Dual {
    /// Create a dual number with explicit value and derivative components.
    #[inline]
    pub fn new(value: f64, deriv: f64) -> Self {
        Self { value, deriv }
    }

    /// Create a constant dual number with derivative `0.0`.
    #[inline]
    pub fn constant(value: f64) -> Self {
        Self { value, deriv: 0.0 }
    }

    /// Create an independent-variable seed dual number with derivative `1.0`.
    #[inline]
    pub fn variable(value: f64) -> Self {
        Self { value, deriv: 1.0 }
    }

    /// Sine: `d/dx sin(u) = cos(u) u'`.
    #[inline]
    pub fn sin(self) -> Self {
        Self::new(self.value.sin(), self.deriv * self.value.cos())
    }

    /// Cosine: `d/dx cos(u) = -sin(u) u'`.
    #[inline]
    pub fn cos(self) -> Self {
        Self::new(self.value.cos(), -self.deriv * self.value.sin())
    }

    /// Natural exponential: `d/dx exp(u) = exp(u) u'`.
    #[inline]
    pub fn exp(self) -> Self {
        let e = self.value.exp();
        Self::new(e, self.deriv * e)
    }

    /// Natural logarithm: `d/dx ln(u) = u' / u`.
    #[inline]
    pub fn ln(self) -> Self {
        Self::new(self.value.ln(), self.deriv / self.value)
    }

    /// Square root: `d/dx sqrt(u) = u' / (2 sqrt(u))`.
    #[inline]
    pub fn sqrt(self) -> Self {
        let s = self.value.sqrt();
        let deriv = if self.value == 0.0 && self.deriv == 0.0 {
            0.0
        } else {
            self.deriv / (2.0 * s)
        };
        Self::new(s, deriv)
    }

    /// Integer power: `d/dx (u^n) = n u^(n - 1) u'`.
    #[inline]
    pub fn powi(self, n: i32) -> Self {
        if n == 0 {
            return Self::new(1.0, 0.0);
        }
        if n == 1 {
            return self;
        }
        let v = self.value.powi(n);
        let d_pow = if n == i32::MIN {
            self.value.powf((n as f64) - 1.0)
        } else {
            self.value.powi(n - 1)
        };
        let deriv = if self.deriv == 0.0 && v.is_finite() && d_pow.is_finite() {
            0.0
        } else {
            (n as f64) * d_pow * self.deriv
        };
        Self::new(v, deriv)
    }

    /// Floating-point power with constant exponent `p`: `d/dx (u^p) = p u^(p - 1) u'`.
    #[inline]
    pub fn powf(self, p: f64) -> Self {
        let v = self.value.powf(p);
        let deriv = if p == 0.0 {
            0.0
        } else if p == 1.0 {
            self.deriv
        } else if self.deriv == 0.0 && v.is_finite() {
            0.0
        } else {
            p * self.value.powf(p - 1.0) * self.deriv
        };
        Self::new(v, deriv)
    }

    /// Absolute value using subderivative `0.0` at `value == 0.0`.
    #[inline]
    pub fn abs(self) -> Self {
        let deriv = if self.value.is_nan() {
            f64::NAN
        } else if self.value > 0.0 {
            self.deriv
        } else if self.value < 0.0 {
            -self.deriv
        } else {
            0.0
        };
        Self::new(self.value.abs(), deriv)
    }
}

impl From<f64> for Dual {
    #[inline]
    fn from(value: f64) -> Self {
        Self::constant(value)
    }
}

impl Neg for Dual {
    type Output = Dual;

    #[inline]
    fn neg(self) -> Dual {
        Dual::new(-self.value, -self.deriv)
    }
}

impl Neg for &Dual {
    type Output = Dual;

    #[inline]
    fn neg(self) -> Dual {
        Dual::new(-self.value, -self.deriv)
    }
}

impl Add<Dual> for Dual {
    type Output = Dual;

    #[inline]
    fn add(self, rhs: Dual) -> Dual {
        Dual::new(self.value + rhs.value, self.deriv + rhs.deriv)
    }
}

impl Add<f64> for Dual {
    type Output = Dual;

    #[inline]
    fn add(self, rhs: f64) -> Dual {
        Dual::new(self.value + rhs, self.deriv)
    }
}

impl Add<Dual> for f64 {
    type Output = Dual;

    #[inline]
    fn add(self, rhs: Dual) -> Dual {
        Dual::new(self + rhs.value, rhs.deriv)
    }
}

impl Sub<Dual> for Dual {
    type Output = Dual;

    #[inline]
    fn sub(self, rhs: Dual) -> Dual {
        Dual::new(self.value - rhs.value, self.deriv - rhs.deriv)
    }
}

impl Sub<f64> for Dual {
    type Output = Dual;

    #[inline]
    fn sub(self, rhs: f64) -> Dual {
        Dual::new(self.value - rhs, self.deriv)
    }
}

impl Sub<Dual> for f64 {
    type Output = Dual;

    #[inline]
    fn sub(self, rhs: Dual) -> Dual {
        Dual::new(self - rhs.value, -rhs.deriv)
    }
}

impl Mul<Dual> for Dual {
    type Output = Dual;

    #[inline]
    fn mul(self, rhs: Dual) -> Dual {
        Dual::new(
            self.value * rhs.value,
            self.deriv * rhs.value + self.value * rhs.deriv,
        )
    }
}

impl Mul<f64> for Dual {
    type Output = Dual;

    #[inline]
    fn mul(self, rhs: f64) -> Dual {
        Dual::new(self.value * rhs, self.deriv * rhs)
    }
}

impl Mul<Dual> for f64 {
    type Output = Dual;

    #[inline]
    fn mul(self, rhs: Dual) -> Dual {
        Dual::new(self * rhs.value, self * rhs.deriv)
    }
}

impl Div<Dual> for Dual {
    type Output = Dual;

    #[inline]
    fn div(self, rhs: Dual) -> Dual {
        Dual::new(
            self.value / rhs.value,
            (self.deriv * rhs.value - self.value * rhs.deriv) / (rhs.value * rhs.value),
        )
    }
}

impl Div<f64> for Dual {
    type Output = Dual;

    #[inline]
    fn div(self, rhs: f64) -> Dual {
        Dual::new(self.value / rhs, self.deriv / rhs)
    }
}

impl Div<Dual> for f64 {
    type Output = Dual;

    #[inline]
    fn div(self, rhs: Dual) -> Dual {
        Dual::new(
            self / rhs.value,
            -self * rhs.deriv / (rhs.value * rhs.value),
        )
    }
}

macro_rules! impl_dual_ref_and_assign {
    ($trait:ident, $method:ident, $assign_trait:ident, $assign_method:ident) => {
        impl $trait<&Dual> for Dual {
            type Output = Dual;

            #[inline]
            fn $method(self, rhs: &Dual) -> Dual {
                $trait::$method(self, *rhs)
            }
        }

        impl $trait<Dual> for &Dual {
            type Output = Dual;

            #[inline]
            fn $method(self, rhs: Dual) -> Dual {
                $trait::$method(*self, rhs)
            }
        }

        impl $trait<&Dual> for &Dual {
            type Output = Dual;

            #[inline]
            fn $method(self, rhs: &Dual) -> Dual {
                $trait::$method(*self, *rhs)
            }
        }

        impl $trait<f64> for &Dual {
            type Output = Dual;

            #[inline]
            fn $method(self, rhs: f64) -> Dual {
                $trait::$method(*self, rhs)
            }
        }

        impl $trait<&Dual> for f64 {
            type Output = Dual;

            #[inline]
            fn $method(self, rhs: &Dual) -> Dual {
                $trait::$method(self, *rhs)
            }
        }

        impl $assign_trait<Dual> for Dual {
            #[inline]
            fn $assign_method(&mut self, rhs: Dual) {
                *self = $trait::$method(*self, rhs);
            }
        }

        impl $assign_trait<&Dual> for Dual {
            #[inline]
            fn $assign_method(&mut self, rhs: &Dual) {
                *self = $trait::$method(*self, *rhs);
            }
        }

        impl $assign_trait<f64> for Dual {
            #[inline]
            fn $assign_method(&mut self, rhs: f64) {
                *self = $trait::$method(*self, rhs);
            }
        }
    };
}

impl_dual_ref_and_assign!(Add, add, AddAssign, add_assign);
impl_dual_ref_and_assign!(Sub, sub, SubAssign, sub_assign);
impl_dual_ref_and_assign!(Mul, mul, MulAssign, mul_assign);
impl_dual_ref_and_assign!(Div, div, DivAssign, div_assign);

impl Sum for Dual {
    fn sum<I: Iterator<Item = Dual>>(iter: I) -> Self {
        iter.fold(Dual::constant(0.0), |acc, x| acc + x)
    }
}

impl<'a> Sum<&'a Dual> for Dual {
    fn sum<I: Iterator<Item = &'a Dual>>(iter: I) -> Self {
        iter.fold(Dual::constant(0.0), |acc, &x| acc + x)
    }
}

fn validate_point(x: &[f64], label: &str) -> Result<()> {
    if x.is_empty() {
        return Err(error(&format!("{label} must be non-empty")));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(error(&format!("{label} contains nonfinite entry")));
    }
    Ok(())
}

/// Evaluate a scalar function `f: R^n -> R` and its exact gradient at `x` in
/// `n` forward-mode AD passes.
pub fn gradient_forward<F>(f: F, x: &[f64]) -> Result<(f64, Vec<f64>)>
where
    F: Fn(&[Dual]) -> Dual,
{
    validate_point(x, "input vector x")?;
    let n = x.len();
    let mut dual_x: Vec<Dual> = x.iter().copied().map(Dual::constant).collect();
    let mut grad = Vec::with_capacity(n);
    let mut value = 0.0;

    for i in 0..n {
        dual_x[i].deriv = 1.0;
        let out = f(&dual_x);
        dual_x[i].deriv = 0.0;

        if !out.value.is_finite() || !out.deriv.is_finite() {
            return Err(error("forward AD produced nonfinite value or derivative"));
        }
        if i == 0 {
            value = out.value;
        }
        grad.push(out.deriv);
    }

    Ok((value, grad))
}

/// Evaluate a vector function `f: R^n -> R^m` and its exact row-major `m x n`
/// Jacobian `J[row][col] = ∂f_row / ∂x_col` in `n` forward-mode AD passes.
pub fn jacobian_forward<F>(f: F, x: &[f64]) -> Result<(Vec<f64>, Vec<Vec<f64>>)>
where
    F: Fn(&[Dual]) -> Vec<Dual>,
{
    validate_point(x, "input vector x")?;
    let n = x.len();
    let mut dual_x: Vec<Dual> = x.iter().copied().map(Dual::constant).collect();
    let mut values = Vec::new();
    let mut jac = Vec::new();
    let mut m = 0usize;

    for col in 0..n {
        dual_x[col].deriv = 1.0;
        let out = f(&dual_x);
        dual_x[col].deriv = 0.0;

        if col == 0 {
            if out.is_empty() {
                return Err(error("jacobian output vector must be non-empty"));
            }
            m = out.len();
            values.reserve_exact(m);
            jac = vec![vec![0.0; n]; m];
            for (row, item) in out.iter().enumerate() {
                if !item.value.is_finite() || !item.deriv.is_finite() {
                    return Err(error("forward AD Jacobian produced nonfinite entry"));
                }
                values.push(item.value);
                jac[row][0] = item.deriv;
            }
        } else {
            if out.len() != m {
                return Err(error("inconsistent output length across Jacobian passes"));
            }
            for (row, item) in out.iter().enumerate() {
                if !item.value.is_finite() || !item.deriv.is_finite() {
                    return Err(error("forward AD Jacobian produced nonfinite entry"));
                }
                jac[row][col] = item.deriv;
            }
        }
    }

    Ok((values, jac))
}

/// Stopping and line-search configuration for [`bfgs_minimize`] and
/// [`bfgs_minimize_ad`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BfgsOptions {
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub step_tolerance: f64,
    pub max_line_search: usize,
}

impl Default for BfgsOptions {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            gradient_tolerance: 1e-10,
            step_tolerance: 1e-14,
            max_line_search: 40,
        }
    }
}

/// Convergence diagnostics returned by [`bfgs_minimize`] and
/// [`bfgs_minimize_ad`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BfgsReport {
    pub iterations: usize,
    pub value: f64,
    pub gradient_norm: f64,
}

fn validate_bfgs_options(options: BfgsOptions) -> Result<()> {
    if options.max_iterations == 0 {
        return Err(error("BFGS max_iterations must be at least 1"));
    }
    if !options.gradient_tolerance.is_finite() || options.gradient_tolerance <= 0.0 {
        return Err(error("BFGS gradient_tolerance must be finite and positive"));
    }
    if !options.step_tolerance.is_finite() || options.step_tolerance < 0.0 {
        return Err(error("BFGS step_tolerance must be finite and >= 0"));
    }
    if options.max_line_search == 0 {
        return Err(error("BFGS max_line_search must be at least 1"));
    }
    Ok(())
}

fn l2_norm(v: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &x in v {
        if !x.is_finite() {
            return f64::NAN;
        }
        let ax = x.abs();
        if ax > max_abs {
            max_abs = ax;
        }
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    let mut sum_sq = 0.0_f64;
    for &x in v {
        let scaled = x / max_abs;
        sum_sq += scaled * scaled;
    }
    max_abs * sum_sq.sqrt()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn reset_identity(h: &mut [f64], n: usize) {
    h.fill(0.0);
    for i in 0..n {
        h[i * n + i] = 1.0;
    }
}

fn validate_eval_output(val: f64, grad: &[f64], n: usize) -> Result<()> {
    if !val.is_finite() {
        return Err(error("objective evaluation returned nonfinite value"));
    }
    if grad.len() != n {
        return Err(error("gradient length does not match input dimension"));
    }
    if grad.iter().any(|v| !v.is_finite()) {
        return Err(error("objective evaluation returned nonfinite gradient"));
    }
    Ok(())
}

/// Minimize a smooth scalar objective `eval(x) -> Result<(value, gradient)>`
/// starting from `x0` using BFGS quasi-Newton updates and backtracking Armijo
/// line search.
pub fn bfgs_minimize<F>(eval: F, x0: &[f64], options: BfgsOptions) -> Result<(Vec<f64>, BfgsReport)>
where
    F: Fn(&[f64]) -> Result<(f64, Vec<f64>)>,
{
    validate_point(x0, "initial iterate x0")?;
    validate_bfgs_options(options)?;

    let n = x0.len();
    let h_len = n
        .checked_mul(n)
        .ok_or_else(|| error("BFGS inverse Hessian dimension overflow"))?;

    let mut x = x0.to_vec();
    let (mut f_val, mut g) = eval(&x)?;
    validate_eval_output(f_val, &g, n)?;

    let g_norm = l2_norm(&g);
    if !g_norm.is_finite() {
        return Err(error("nonfinite initial gradient norm"));
    }
    if g_norm <= options.gradient_tolerance {
        return Ok((
            x,
            BfgsReport {
                iterations: 0,
                value: f_val,
                gradient_norm: g_norm,
            },
        ));
    }

    let mut h = vec![0.0; h_len];
    reset_identity(&mut h, n);

    let mut p = vec![0.0; n];
    let mut x_trial = vec![0.0; n];
    let mut s = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut hy = vec![0.0; n];

    for iter in 1..=options.max_iterations {
        for i in 0..n {
            let row = &h[i * n..(i + 1) * n];
            p[i] = -dot(row, &g);
        }

        let mut slope = dot(&g, &p);
        if !slope.is_finite() || slope >= 0.0 {
            reset_identity(&mut h, n);
            for i in 0..n {
                p[i] = -g[i];
            }
            slope = dot(&g, &p);
            if !slope.is_finite() || slope >= 0.0 {
                return Err(error("BFGS failed to form a valid descent direction"));
            }
        }

        let mut alpha = 1.0;
        let mut accepted = None;
        for _ in 0..options.max_line_search {
            for i in 0..n {
                x_trial[i] = x[i] + alpha * p[i];
            }
            if x_trial.iter().all(|v| v.is_finite()) {
                if let Ok((f_trial, g_trial)) = eval(&x_trial) {
                    if f_trial.is_finite()
                        && g_trial.len() == n
                        && g_trial.iter().all(|v| v.is_finite())
                        && f_trial <= f_val + ARMIJO_C1 * alpha * slope
                    {
                        accepted = Some((f_trial, g_trial));
                        break;
                    }
                }
            }
            alpha *= 0.5;
        }

        let (f_next, g_next) = match accepted {
            Some(pair) => pair,
            None => return Err(error("BFGS line search failed to achieve Armijo decrease")),
        };

        for i in 0..n {
            s[i] = x_trial[i] - x[i];
            y[i] = g_next[i] - g[i];
        }
        x.copy_from_slice(&x_trial);
        f_val = f_next;
        g = g_next;

        let next_g_norm = l2_norm(&g);
        let s_norm = l2_norm(&s);
        if !next_g_norm.is_finite() || !s_norm.is_finite() {
            return Err(error("BFGS encountered nonfinite iterate diagnostics"));
        }

        if next_g_norm <= options.gradient_tolerance || s_norm <= options.step_tolerance {
            return Ok((
                x,
                BfgsReport {
                    iterations: iter,
                    value: f_val,
                    gradient_norm: next_g_norm,
                },
            ));
        }

        let y_norm = l2_norm(&y);
        let ys = dot(&y, &s);
        if y_norm.is_finite() && ys.is_finite() && ys > BFGS_CURVATURE_GUARD * y_norm * s_norm {
            let rho = 1.0 / ys;
            for i in 0..n {
                let row = &h[i * n..(i + 1) * n];
                hy[i] = dot(row, &y);
            }
            let y_hy = dot(&y, &hy);
            let coeff = rho + rho * rho * y_hy;
            if rho.is_finite() && coeff.is_finite() && hy.iter().all(|v| v.is_finite()) {
                for i in 0..n {
                    for j in i..n {
                        let updated = h[i * n + j] - rho * (s[i] * hy[j] + hy[i] * s[j])
                            + coeff * s[i] * s[j];
                        h[i * n + j] = updated;
                        h[j * n + i] = updated;
                    }
                }
            }
        }
    }

    Err(error("BFGS did not converge within max_iterations"))
}

/// Minimize a scalar function `f: &[Dual] -> Dual` starting from `x0` using
/// forward-mode AD ([`gradient_forward`]) and [`bfgs_minimize`].
pub fn bfgs_minimize_ad<F>(f: F, x0: &[f64], options: BfgsOptions) -> Result<(Vec<f64>, BfgsReport)>
where
    F: Fn(&[Dual]) -> Dual,
{
    bfgs_minimize(|x| gradient_forward(&f, x), x0, options)
}
