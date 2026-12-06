//! Matrix-free operator evaluation (`v2::matrix_free`, ADR-0014).
//!
//! [`MatrixFree`] bundles a triangulation, a [`DoFHandler`], a finite element,
//! a quadrature rule and a mapping. Geometry-dependent data -- per-cell local
//! DoF indices, orientation signs, quadrature weights and physical shape
//! gradients -- is computed once at construction, so applying the operator
//! never touches the mapping again.
//!
//! The built-in operator is the Poisson bilinear form
//! `a(u, v) = sum_cells sum_q JxW_q sum_comp grad(u) . grad(v)`, applied
//! cell-by-cell with a gather/integrate/scatter-add loop. [`MatrixFree::cell_loop`]
//! exposes the same gather/scatter skeleton to other integrands.
//!
//! All types and algorithms in this module are implemented from first principles
//! under ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use std::fmt;
use std::sync::Arc;

use crate::base::{Quadrature, Scalar, Tensor1};
use crate::dofs::DoFHandler;
use crate::fe::FiniteElement;
use crate::fe_values::{FEValues, UpdateFlags};
use crate::grid::{FlatTriangulation, Triangulation};
use crate::lac::{LinearOperator, VectorSpace};
use crate::mapping::{Mapping, MappingQ1};
use crate::parallel::par_map_indexed;
use crate::{Result, error};

/// Tolerance used when checking that quadrature points and finite-element
/// support points lie inside the reference cell `[0, 1]^DIM`.
const REFERENCE_TOL: f64 = 1e-5;

/// Precomputed geometry and DoF connectivity of one cell.
///
/// `grads` is laid out as `((q * n_local) + i) * n_components + comp`, matching
/// the evaluation order of the integration loop.
struct CellCache<const DIM: usize, T> {
    /// Global DoF index of every local DoF.
    dofs: Vec<usize>,
    /// Orientation sign of every local DoF (`x_local = sign * x_global`).
    signs: Vec<i8>,
    /// Mapped quadrature weight of every quadrature point.
    jxw: Vec<T>,
    /// Physical shape gradients of every `(quadrature point, local DoF, component)`.
    grads: Vec<Tensor1<DIM, T>>,
}

/// Matrix-free finite-element operator over a triangulation, with scalar `T`
/// (`f64` by default).
///
/// The type parameter `TRI` is the triangulation type and `M` the mapping
/// type; the defaults match the crate's owning [`FlatTriangulation`] and
/// [`MappingQ1`]. Construction precomputes per-cell DoF indices, orientation
/// signs, quadrature weights and physical shape gradients, and validates that
/// the finite element, quadrature, DoF handler and triangulation are mutually
/// compatible.
///
/// The built-in [`MatrixFree::vmult`] applies the Poisson operator; use
/// [`MatrixFree::cell_loop`] to reuse the gather/scatter machinery with a
/// different cell integrand. [`MatrixFree`] implements
/// [`LinearOperator`] over `Vec<T>`.
pub struct MatrixFree<
    const DIM: usize,
    const SPACEDIM: usize = DIM,
    T = f64,
    TRI = FlatTriangulation<DIM, SPACEDIM, T>,
    M = MappingQ1<DIM, SPACEDIM, T>,
> {
    triangulation: TRI,
    dof_handler: DoFHandler<DIM, SPACEDIM, T>,
    fe: Arc<dyn FiniteElement<DIM, T>>,
    quadrature: Quadrature<DIM, T>,
    mapping: M,
    n_dofs: usize,
    n_q_points: usize,
    n_components: usize,
    dofs_per_cell: usize,
    cells: Vec<CellCache<DIM, T>>,
}

impl<const DIM: usize, const SPACEDIM: usize, T, TRI, M> fmt::Debug
    for MatrixFree<DIM, SPACEDIM, T, TRI, M>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MatrixFree")
            .field("n_dofs", &self.n_dofs)
            .field("n_cells", &self.cells.len())
            .field("dofs_per_cell", &self.dofs_per_cell)
            .field("n_q_points", &self.n_q_points)
            .finish_non_exhaustive()
    }
}

/// Validate that `point` lies inside `[0, 1]^DIM` within [`REFERENCE_TOL`].
fn point_in_reference_cell<const DIM: usize, T: Scalar>(point: crate::base::Point<DIM, T>) -> bool {
    point
        .0
        .iter()
        .all(|&c| c.to_f64() >= -REFERENCE_TOL && c.to_f64() <= 1.0 + REFERENCE_TOL)
}

impl<const DIM: usize, const SPACEDIM: usize, T, TRI, M> MatrixFree<DIM, SPACEDIM, T, TRI, M>
where
    T: Scalar,
    TRI: Triangulation<DIM, SPACEDIM, T>,
    M: Mapping<DIM, SPACEDIM, T>,
{
    /// Build the operator and precompute all per-cell data.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when the DoF handler was not distributed over exactly
    /// this triangulation (cell-count mismatch), when `fe` does not match the
    /// DoF handler (`dofs_per_cell`, component count, or support-point count),
    /// when a quadrature point or finite-element support point lies outside
    /// `[0, 1]^DIM`, or when a cell geometry cannot be evaluated (for example an
    /// inverted cell or a non-finite Jacobian).
    pub fn new(
        triangulation: TRI,
        dof_handler: DoFHandler<DIM, SPACEDIM, T>,
        fe: Arc<dyn FiniteElement<DIM, T>>,
        quadrature: Quadrature<DIM, T>,
        mapping: M,
    ) -> Result<Self> {
        if triangulation.n_active_cells() != dof_handler.n_cells() {
            return Err(error(
                "MatrixFree: DoFHandler cell count does not match the triangulation",
            ));
        }
        let dofs_per_cell = fe.n_dofs_per_cell();
        if dofs_per_cell == 0 {
            return Err(error(
                "MatrixFree: finite element has no degrees of freedom",
            ));
        }
        if dofs_per_cell != dof_handler.dofs_per_cell() {
            return Err(error(
                "MatrixFree: finite element and DoFHandler disagree on dofs_per_cell",
            ));
        }
        let n_components = fe.n_components();
        if n_components == 0 {
            return Err(error("MatrixFree: finite element has zero components"));
        }
        if n_components != dof_handler.n_components() {
            return Err(error(
                "MatrixFree: finite element and DoFHandler disagree on component count",
            ));
        }
        if fe.support_points().len() != dofs_per_cell {
            return Err(error(
                "MatrixFree: finite element support point count does not match n_dofs_per_cell",
            ));
        }
        if fe
            .support_points()
            .iter()
            .any(|&point| !point_in_reference_cell::<DIM, T>(point))
        {
            return Err(error(
                "MatrixFree: finite element support point outside the reference cell",
            ));
        }
        let n_q_points = quadrature.len();
        if n_q_points == 0 {
            return Err(error("MatrixFree: quadrature rule must not be empty"));
        }
        if quadrature
            .points()
            .iter()
            .any(|&point| !point_in_reference_cell::<DIM, T>(point))
        {
            return Err(error(
                "MatrixFree: quadrature point outside the reference cell",
            ));
        }

        // The closure is pure: each cell independently builds its own FEValues
        // and returns its own cache. Results are collected in cell order, so
        // the stored data is bit-identical with and without `parallel`.
        let cells = par_map_indexed(triangulation.n_active_cells(), |cell| {
            let geometry = triangulation.cell_geometry(cell)?;
            let mut fe_values = FEValues::new(
                &mapping,
                &*fe,
                &quadrature,
                UpdateFlags::GRADIENTS | UpdateFlags::JXW,
            )?;
            fe_values.reinit(&geometry)?;
            let mut jxw = Vec::with_capacity(n_q_points);
            let mut grads = Vec::with_capacity(n_q_points * dofs_per_cell * n_components);
            for q in 0..n_q_points {
                jxw.push(fe_values.jxw(q));
                for i in 0..dofs_per_cell {
                    for comp in 0..n_components {
                        grads.push(fe_values.shape_grad_component(i, comp, q));
                    }
                }
            }
            Ok(CellCache {
                dofs: dof_handler.cell_dofs(cell)?.to_vec(),
                signs: dof_handler.cell_dof_signs(cell)?.to_vec(),
                jxw,
                grads,
            })
        });
        let cells: Vec<CellCache<DIM, T>> = cells.into_iter().collect::<Result<_>>()?;
        let n_dofs = dof_handler.n_dofs();

        Ok(Self {
            triangulation,
            dof_handler,
            fe,
            quadrature,
            mapping,
            n_dofs,
            n_q_points,
            n_components,
            dofs_per_cell,
            cells,
        })
    }

    /// Total number of global degrees of freedom.
    pub fn n_dofs(&self) -> usize {
        self.n_dofs
    }

    /// Number of DoFs in the vectors this operator acts on.
    ///
    /// No constraints are attached yet, so this equals [`Self::n_dofs`]; the
    /// accessor exists so callers do not have to assume that.
    pub fn m_dofs(&self) -> usize {
        self.n_dofs
    }

    /// Number of active cells.
    pub fn n_cells(&self) -> usize {
        self.cells.len()
    }

    /// Number of local DoFs per cell.
    pub fn dofs_per_cell(&self) -> usize {
        self.dofs_per_cell
    }

    /// Number of quadrature points per cell.
    pub fn n_quadrature_points(&self) -> usize {
        self.n_q_points
    }

    /// The underlying DoF handler.
    pub fn dof_handler(&self) -> &DoFHandler<DIM, SPACEDIM, T> {
        &self.dof_handler
    }

    /// The underlying triangulation.
    pub fn triangulation(&self) -> &TRI {
        &self.triangulation
    }

    /// The finite element this operator was built for.
    pub fn finite_element(&self) -> &dyn FiniteElement<DIM, T> {
        &*self.fe
    }

    /// The quadrature rule this operator was built for.
    pub fn quadrature(&self) -> &Quadrature<DIM, T> {
        &self.quadrature
    }

    /// The mapping this operator was built for.
    pub fn mapping(&self) -> &M {
        &self.mapping
    }

    /// Validate vector lengths and the finiteness of `src`.
    fn validate_vectors(&self, src: &[T], dst: &[T]) -> Result<()> {
        if src.len() != self.n_dofs || dst.len() != self.n_dofs {
            return Err(error("MatrixFree: vector dimension mismatch"));
        }
        if src.iter().any(|value| !T::is_finite(*value)) {
            return Err(error("MatrixFree: input vector must be finite"));
        }
        Ok(())
    }

    /// Local Poisson action on one cell: `out = A_cell * u_local`.
    fn poisson_cell(&self, cell: usize, u: &[T], out: &mut [T]) {
        let cache = &self.cells[cell];
        let n_local = cache.dofs.len();
        out.fill(T::zero());
        let mut grad_u = vec![Tensor1::<DIM, T>::zero(); self.n_components];
        for q in 0..self.n_q_points {
            for gradient in &mut grad_u {
                *gradient = Tensor1::zero();
            }
            for i in 0..n_local {
                let ui = u[i];
                for comp in 0..self.n_components {
                    let index = (q * n_local + i) * self.n_components + comp;
                    grad_u[comp] = grad_u[comp] + cache.grads[index].scale(ui);
                }
            }
            let jxw = cache.jxw[q];
            for i in 0..n_local {
                let mut sum = T::zero();
                for comp in 0..self.n_components {
                    let index = (q * n_local + i) * self.n_components + comp;
                    sum += cache.grads[index].dot(grad_u[comp]);
                }
                out[i] += jxw * sum;
            }
        }
    }

    /// Apply the Poisson operator: `dst = A * src`, overwriting `dst`.
    ///
    /// Cell contributions are computed independently and scattered serially in
    /// cell order, so the result is bit-identical with and without the
    /// `parallel` feature.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when the vector lengths do not match [`Self::n_dofs`],
    /// when `src` contains non-finite values, or when a scatter-add overflows
    /// to a non-finite value.
    pub fn vmult(&self, dst: &mut [T], src: &[T]) -> Result<()> {
        self.validate_vectors(src, dst)?;
        let local: Vec<Vec<T>> = par_map_indexed(self.cells.len(), |cell| {
            let cache = &self.cells[cell];
            let mut u = vec![T::zero(); cache.dofs.len()];
            for (i, (&dof, &sign)) in cache.dofs.iter().zip(cache.signs.iter()).enumerate() {
                u[i] = T::from_f64(sign as f64) * src[dof];
            }
            let mut out = vec![T::zero(); cache.dofs.len()];
            self.poisson_cell(cell, &u, &mut out);
            out
        });

        dst.fill(T::zero());
        for (cell, out) in local.iter().enumerate() {
            let cache = &self.cells[cell];
            for (i, &dof) in cache.dofs.iter().enumerate() {
                dst[dof] += T::from_f64(cache.signs[i] as f64) * out[i];
            }
        }
        if dst.iter().any(|value| !T::is_finite(*value)) {
            return Err(error("MatrixFree: non-finite operator result"));
        }
        Ok(())
    }

    /// Run a user kernel on every cell with the matrix-free gather/scatter
    /// skeleton.
    ///
    /// For each cell the kernel receives
    ///
    /// - the zero-based cell index,
    /// - the gathered local input `u_local[i] = sign_i * src[dof_i]`,
    /// - a zeroed local output buffer `y_local` of `dofs_per_cell()` entries.
    ///
    /// After the kernel returns, `dst[dof_i] += sign_i * y_local[i]`. `dst` is
    /// zeroed before the loop and the cells are visited serially in index
    /// order, so the result is deterministic. This lets other integrands reuse
    /// the precomputed connectivity and sign handling; a Poisson kernel can
    /// rebuild [`FEValues`] for the cell inside the closure.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when the vector lengths do not match [`Self::n_dofs`],
    /// when `src` contains non-finite values, or when the kernel fails.
    pub fn cell_loop<F>(&self, src: &[T], dst: &mut [T], mut kernel: F) -> Result<()>
    where
        F: FnMut(usize, &[T], &mut [T]) -> Result<()>,
    {
        self.validate_vectors(src, dst)?;
        dst.fill(T::zero());
        let mut local_in = vec![T::zero(); self.dofs_per_cell];
        let mut local_out = vec![T::zero(); self.dofs_per_cell];
        for cell in 0..self.cells.len() {
            let cache = &self.cells[cell];
            for (i, (&dof, &sign)) in cache.dofs.iter().zip(cache.signs.iter()).enumerate() {
                local_in[i] = T::from_f64(sign as f64) * src[dof];
                local_out[i] = T::zero();
            }
            kernel(cell, &local_in, &mut local_out)?;
            for (i, &dof) in cache.dofs.iter().enumerate() {
                dst[dof] += T::from_f64(cache.signs[i] as f64) * local_out[i];
            }
        }
        if dst.iter().any(|value| !T::is_finite(*value)) {
            return Err(error("MatrixFree: non-finite cell loop result"));
        }
        Ok(())
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T, TRI, M> LinearOperator<Vec<T>, T>
    for MatrixFree<DIM, SPACEDIM, T, TRI, M>
where
    T: Scalar,
    Vec<T>: VectorSpace<T>,
    TRI: Triangulation<DIM, SPACEDIM, T>,
    M: Mapping<DIM, SPACEDIM, T>,
{
    fn dim(&self) -> usize {
        self.n_dofs
    }

    fn vmult(&self, dst: &mut Vec<T>, src: &Vec<T>) -> Result<()> {
        MatrixFree::vmult(self, dst.as_mut_slice(), src.as_slice())
    }
}
