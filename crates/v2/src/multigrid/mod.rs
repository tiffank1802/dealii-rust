//! Geometric multigrid: level hierarchies, transfers, smoothers and cycles
//! (`v2::multigrid`, ADR-0014).
//!
//! [`GeometricMultigrid`] builds a hierarchy from a coarse
//! [`FlatTriangulation`] by uniform refinement.
//! Every level gets its own [`DoFHandler`], a
//! matrix-free Poisson operator ([`MatrixFree`]) and the assembled level
//! operator ([`LevelMatrix`]). Prolongation embeds coarse DoFs in the fine
//! space by evaluating the coarse shape functions at the fine support points;
//! restriction is its adjoint. The V-cycle uses [`SmootherKind::Jacobi`] or
//! [`SmootherKind::Ssor`] smoothing and an exact dense solve on the coarsest
//! level, and implements both [`Preconditioner`] and [`LinearOperator`].
//!
//! All types and algorithms in this module are implemented from first principles
//! under ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

mod level;
mod smoothing;
mod transfer;

pub use level::LevelMatrix;
pub use smoothing::SmootherKind;

use std::sync::Arc;

use crate::base::{Quadrature, Scalar};
use crate::dofs::DoFHandler;
use crate::fe::FiniteElement;
use crate::grid::FlatTriangulation;
use crate::lac::{LinearOperator, Preconditioner, VectorSpace};
use crate::mapping::{Mapping, MappingQ1};
use crate::matrix_free::MatrixFree;
use crate::{Result, error};

use level::assemble_level;
use smoothing::smooth;
use transfer::build_prolongation;

/// One level of the multigrid hierarchy.
struct Level<const DIM: usize, const SPACEDIM: usize, T, M> {
    matrix_free: MatrixFree<DIM, SPACEDIM, T, FlatTriangulation<DIM, SPACEDIM, T>, M>,
    matrix: LevelMatrix<T>,
    diagonal: Vec<T>,
    /// Boundary DoFs carrying homogeneous Dirichlet data.
    boundary: Vec<bool>,
}

/// Geometric multigrid preconditioner over a uniformly refined hierarchy with
/// scalar `T` (`f64` by default).
///
/// The hierarchy is built from a coarse triangulation and `n_levels - 1`
/// uniform refinements. The same finite element, quadrature rule and mapping
/// are used on every level. [`Self::cycle`] applies one V-cycle; the
/// [`Preconditioner`] and [`LinearOperator`] implementations expose the same
/// operation to the Krylov solvers of [`crate::lac`].
///
/// Smoothing is tuned with [`Self::set_smoother`] and
/// [`Self::set_smoothing_steps`].
pub struct GeometricMultigrid<
    const DIM: usize,
    const SPACEDIM: usize = DIM,
    T = f64,
    M = MappingQ1<DIM, SPACEDIM, T>,
> {
    levels: Vec<Level<DIM, SPACEDIM, T, M>>,
    /// `prolongations[l][fine]` lists `(coarse DoF, weight)` for level `l + 1`
    /// DoF `fine`, embedding level `l` into level `l + 1`.
    prolongations: Vec<Vec<Vec<(usize, T)>>>,
    pre_smoothing: usize,
    post_smoothing: usize,
    smoother: SmootherKind<T>,
}

impl<const DIM: usize, const SPACEDIM: usize, T, M> GeometricMultigrid<DIM, SPACEDIM, T, M>
where
    T: Scalar,
    M: Mapping<DIM, SPACEDIM, T> + Clone,
{
    /// Build the hierarchy from `coarse` with `n_levels` levels.
    ///
    /// `n_levels == 1` makes the coarse level the finest one; the V-cycle then
    /// reduces to the exact dense solve.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `n_levels` is zero, when uniform refinement or DoF
    /// distribution fails, when the finite element, quadrature and
    /// triangulation are incompatible, or when the coarse support points
    /// cannot be embedded in the fine space (for example a discontinuous
    /// element that is not nested under refinement).
    pub fn new(
        coarse: FlatTriangulation<DIM, SPACEDIM, T>,
        fe: Arc<dyn FiniteElement<DIM, T>>,
        quadrature: Quadrature<DIM, T>,
        mapping: M,
        n_levels: usize,
    ) -> Result<Self> {
        if n_levels == 0 {
            return Err(error("multigrid: n_levels must be at least 1"));
        }

        let mut triangulations = Vec::with_capacity(n_levels);
        triangulations.push(coarse);
        for _ in 1..n_levels {
            let mut refined = triangulations
                .last()
                .ok_or_else(|| error("multigrid: missing coarse triangulation"))?
                .clone();
            refined.refine_uniformly()?;
            triangulations.push(refined);
        }

        let mut levels = Vec::with_capacity(n_levels);
        for triangulation in &triangulations {
            let dof_handler = DoFHandler::distribute_dofs(triangulation, &*fe, &mapping)?;
            let matrix_free = MatrixFree::new(
                triangulation.clone(),
                dof_handler,
                Arc::clone(&fe),
                quadrature.clone(),
                mapping.clone(),
            )?;
            let matrix = assemble_level(
                triangulation,
                matrix_free.dof_handler(),
                &*fe,
                &quadrature,
                &mapping,
            )?;
            let diagonal = matrix.diagonal();
            let mut boundary = vec![false; matrix.rows()];
            for &dof in matrix_free.dof_handler().boundary_dofs() {
                boundary[dof] = true;
            }
            levels.push(Level {
                matrix_free,
                matrix,
                diagonal,
                boundary,
            });
        }

        let mut prolongations = Vec::with_capacity(n_levels - 1);
        for level in 0..n_levels - 1 {
            prolongations.push(build_prolongation(
                &triangulations[level],
                levels[level].matrix_free.dof_handler(),
                levels[level + 1].matrix_free.dof_handler(),
                &*fe,
                &mapping,
            )?);
        }

        Ok(Self {
            levels,
            prolongations,
            pre_smoothing: 1,
            post_smoothing: 1,
            smoother: SmootherKind::default(),
        })
    }

    /// Number of levels in the hierarchy.
    pub fn n_levels(&self) -> usize {
        self.levels.len()
    }

    /// Index of the finest level.
    pub fn finest_level(&self) -> usize {
        self.levels.len() - 1
    }

    /// DoF handler of `level`.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `level` is out of range.
    pub fn level_dof_handler(&self, level: usize) -> Result<&DoFHandler<DIM, SPACEDIM, T>> {
        self.levels
            .get(level)
            .map(|level| level.matrix_free.dof_handler())
            .ok_or_else(|| error("multigrid: level index out of bounds"))
    }

    /// Assembled Poisson operator of `level`.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `level` is out of range.
    pub fn level_matrix(&self, level: usize) -> Result<&LevelMatrix<T>> {
        self.levels
            .get(level)
            .map(|level| &level.matrix)
            .ok_or_else(|| error("multigrid: level index out of bounds"))
    }

    /// Prolongation of `level` to `level + 1`.
    ///
    /// Entry `i` of the returned table lists the `(coarse DoF, weight)` pairs
    /// that interpolate level `level + 1` DoF `i` from the coarse level.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `level` is not a coarse level of a transfer.
    pub fn prolongation(&self, level: usize) -> Result<&[Vec<(usize, T)>]> {
        self.prolongations
            .get(level)
            .map(Vec::as_slice)
            .ok_or_else(|| error("multigrid: transfer level index out of bounds"))
    }

    /// `dst = P * src` on the transfer from `level` to `level + 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] on a transfer-level or vector dimension mismatch, or a
    /// non-finite input.
    pub fn prolongate(&self, level: usize, dst: &mut [T], src: &[T]) -> Result<()> {
        let prolongation = self.prolongation(level)?;
        self.validate_transfer(level, dst.len(), src)?;
        dst.fill(T::zero());
        for (fine, row) in prolongation.iter().enumerate() {
            let mut sum = T::zero();
            for &(coarse, weight) in row {
                sum += weight * src[coarse];
            }
            dst[fine] = sum;
        }
        Ok(())
    }

    /// `dst += P * src` on the transfer from `level` to `level + 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] on a transfer-level or vector dimension mismatch, or a
    /// non-finite input.
    pub fn prolongate_add(&self, level: usize, dst: &mut [T], src: &[T]) -> Result<()> {
        let prolongation = self.prolongation(level)?;
        self.validate_transfer(level, dst.len(), src)?;
        for (fine, row) in prolongation.iter().enumerate() {
            let mut sum = T::zero();
            for &(coarse, weight) in row {
                sum += weight * src[coarse];
            }
            dst[fine] += sum;
        }
        Ok(())
    }

    /// `dst = P^T * src` on the transfer from `level` to `level + 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] on a transfer-level or vector dimension mismatch, or a
    /// non-finite input.
    pub fn restrict(&self, level: usize, dst: &mut [T], src: &[T]) -> Result<()> {
        let prolongation = self.prolongation(level)?;
        let fine = self
            .levels
            .get(level + 1)
            .map(|level| level.matrix.rows())
            .ok_or_else(|| error("multigrid: transfer level index out of bounds"))?;
        let coarse = self.levels[level].matrix.rows();
        if dst.len() != coarse || src.len() != fine {
            return Err(error("multigrid: restriction vector dimension mismatch"));
        }
        if src.iter().any(|value| !T::is_finite(*value)) {
            return Err(error("multigrid: restriction input must be finite"));
        }
        dst.fill(T::zero());
        for (fine_dof, row) in prolongation.iter().enumerate() {
            let value = src[fine_dof];
            for &(coarse_dof, weight) in row {
                dst[coarse_dof] += weight * value;
            }
        }
        Ok(())
    }

    /// Shared validation of a prolongation input/output pair.
    fn validate_transfer(&self, level: usize, fine: usize, src: &[T]) -> Result<()> {
        let coarse = self.levels[level].matrix.rows();
        let expected_fine = self.levels[level + 1].matrix.rows();
        if src.len() != coarse || fine != expected_fine {
            return Err(error("multigrid: prolongation vector dimension mismatch"));
        }
        if src.iter().any(|value| !T::is_finite(*value)) {
            return Err(error("multigrid: prolongation input must be finite"));
        }
        Ok(())
    }

    /// Set the smoother.
    pub fn set_smoother(&mut self, smoother: SmootherKind<T>) {
        self.smoother = smoother;
    }

    /// Current smoother.
    pub fn smoother(&self) -> &SmootherKind<T> {
        &self.smoother
    }

    /// Set the number of pre- and post-smoothing steps.
    pub fn set_smoothing_steps(&mut self, pre: usize, post: usize) {
        self.pre_smoothing = pre;
        self.post_smoothing = post;
    }

    /// Number of pre-smoothing steps.
    pub fn pre_smoothing_steps(&self) -> usize {
        self.pre_smoothing
    }

    /// Number of post-smoothing steps.
    pub fn post_smoothing_steps(&self) -> usize {
        self.post_smoothing
    }

    /// Apply one smoother sweep on `level` as the correction
    /// `x <- x + M^{-1} (b - A x)`.
    fn apply_smoother(&self, level: usize, x: &mut [T], b: &[T]) -> Result<()> {
        let data = &self.levels[level];
        smooth(&data.matrix, &data.diagonal, &self.smoother, x, b)
    }

    /// Recursive V-cycle on `level`: `x <- x + M_level^{-1} (b - A x)`.
    fn v_cycle(&self, level: usize, x: &mut [T], b: &[T]) -> Result<()> {
        if level == 0 {
            let mut solution = vec![T::zero(); b.len()];
            self.levels[0].matrix.solve(&mut solution, b)?;
            for (xi, si) in x.iter_mut().zip(solution) {
                *xi += si;
            }
            return Ok(());
        }

        for _ in 0..self.pre_smoothing {
            self.apply_smoother(level, x, b)?;
        }

        let mut ax = vec![T::zero(); b.len()];
        self.levels[level].matrix_free.vmult(&mut ax, x)?;
        let mut residual = vec![T::zero(); b.len()];
        for (i, ri) in residual.iter_mut().enumerate() {
            // The matrix-free operator is unconstrained; `x` vanishes on the
            // boundary, so only the boundary rows differ from the Dirichlet
            // level operator and they are projected out here.
            *ri = if self.levels[level].boundary[i] {
                T::zero()
            } else {
                b[i] - ax[i]
            };
        }

        let coarse_size = self.levels[level - 1].matrix.rows();
        let mut coarse_rhs = vec![T::zero(); coarse_size];
        self.restrict(level - 1, &mut coarse_rhs, &residual)?;
        // The correction must vanish on the boundary: project the restricted
        // residual onto the homogeneous Dirichlet subspace before the coarse
        // solve, otherwise the coarse correction would move boundary values.
        for (value, &is_boundary) in coarse_rhs
            .iter_mut()
            .zip(self.levels[level - 1].boundary.iter())
        {
            if is_boundary {
                *value = T::zero();
            }
        }
        let mut coarse_error = vec![T::zero(); coarse_size];
        self.v_cycle(level - 1, &mut coarse_error, &coarse_rhs)?;
        self.prolongate_add(level - 1, x, &coarse_error)?;

        for _ in 0..self.post_smoothing {
            self.apply_smoother(level, x, b)?;
        }
        Ok(())
    }

    /// Apply one V-cycle: `dst = M^{-1} src` starting from a zero initial guess.
    ///
    /// Boundary DoFs carry homogeneous Dirichlet data: they are held at zero
    /// inside the cycle and copied through unchanged (`dst[b] = src[b]`), which
    /// makes the V-cycle a symmetric positive definite preconditioner for the
    /// Dirichlet system.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] on a finest-level vector dimension mismatch or a
    /// non-finite input.
    pub fn cycle(&self, dst: &mut [T], src: &[T]) -> Result<()> {
        let finest = self.finest_level();
        let n = self.levels[finest].matrix.rows();
        if src.len() != n || dst.len() != n {
            return Err(error("multigrid: cycle vector dimension mismatch"));
        }
        if src.iter().any(|value| !T::is_finite(*value)) {
            return Err(error("multigrid: cycle input must be finite"));
        }
        let mut rhs = src.to_vec();
        for (value, &is_boundary) in rhs.iter_mut().zip(self.levels[finest].boundary.iter()) {
            if is_boundary {
                *value = T::zero();
            }
        }
        dst.fill(T::zero());
        self.v_cycle(finest, dst, &rhs)?;
        for (i, &is_boundary) in self.levels[finest].boundary.iter().enumerate() {
            if is_boundary {
                dst[i] = src[i];
            }
        }
        Ok(())
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T, M> Preconditioner<Vec<T>, T>
    for GeometricMultigrid<DIM, SPACEDIM, T, M>
where
    T: Scalar,
    Vec<T>: VectorSpace<T>,
    M: Mapping<DIM, SPACEDIM, T> + Clone,
{
    fn apply(&self, dst: &mut Vec<T>, src: &Vec<T>) -> Result<()> {
        GeometricMultigrid::cycle(self, dst.as_mut_slice(), src.as_slice())
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T, M> LinearOperator<Vec<T>, T>
    for GeometricMultigrid<DIM, SPACEDIM, T, M>
where
    T: Scalar,
    Vec<T>: VectorSpace<T>,
    M: Mapping<DIM, SPACEDIM, T> + Clone,
{
    fn dim(&self) -> usize {
        self.levels.last().map_or(0, |level| level.matrix.rows())
    }

    fn vmult(&self, dst: &mut Vec<T>, src: &Vec<T>) -> Result<()> {
        GeometricMultigrid::cycle(self, dst.as_mut_slice(), src.as_slice())
    }
}
