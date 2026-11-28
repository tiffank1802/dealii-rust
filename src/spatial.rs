//! Spatial acceleration structures (BVH, deal.II `arborx` analogue) and
//! 2D Lagrangian particle tracking (`ParticleHandler2d`, deal.II `particles`
//! analogue).
//!
//! Provides:
//! - [`Aabb2`] and [`Aabb3`]: axis-aligned bounding boxes in 2D and 3D.
//! - [`Bvh2`] and [`Bvh3`]: iterative top-down median-split bounding volume
//!   hierarchies supporting point-in-tolerance and box overlap queries, with
//!   convenience constructors from [`Mesh2`], [`QuadMesh`], [`TetMesh`], and
//!   [`HexMesh`].
//! - [`Particle2d`] and [`ParticleHandler2d`]: particle insertion, BVH-accelerated
//!   cell location, and 2nd-order Runge-Kutta (midpoint) advection on [`Mesh2`].
//!
//! All algorithms are original implementations under ADR-0002 with zero
//! external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::{Point2, Point3};
use crate::fe::AffineTriangle;
use crate::grid::{CellId, Mesh2};
use crate::hex::HexMesh;
use crate::quad::QuadMesh;
use crate::tetra::TetMesh;
use crate::{error, Result};
use std::cmp::Ordering;

/// Maximum number of primitives stored in a single BVH leaf node.
const LEAF_MAX_PRIMITIVES: usize = 4;

/// Default dimensionless barycentric tolerance used for particle cell location.
const DEFAULT_LOCATE_TOL: f64 = 1e-12;

/// Dimension-generic axis-aligned bounding box backing [`Aabb2`] and [`Aabb3`].
#[derive(Debug, Copy, Clone, PartialEq)]
struct BoxCore<const D: usize> {
    min: [f64; D],
    max: [f64; D],
}

impl<const D: usize> BoxCore<D> {
    fn new(min: [f64; D], max: [f64; D]) -> Result<Self> {
        let box_ = Self { min, max };
        box_.validate()?;
        Ok(box_)
    }

    fn from_points_iter<I>(points: I) -> Result<Self>
    where
        I: IntoIterator<Item = [f64; D]>,
    {
        let mut iter = points.into_iter();
        let first = iter
            .next()
            .ok_or_else(|| error("bounding box requires at least one point"))?;
        if first.iter().any(|v| !v.is_finite()) {
            return Err(error("bounding box point coordinates must be finite"));
        }
        let mut min = first;
        let mut max = first;
        for pt in iter {
            for d in 0..D {
                if !pt[d].is_finite() {
                    return Err(error("bounding box point coordinates must be finite"));
                }
                min[d] = min[d].min(pt[d]);
                max[d] = max[d].max(pt[d]);
            }
        }
        Ok(Self { min, max })
    }

    fn validate(&self) -> Result<()> {
        for d in 0..D {
            if !self.min[d].is_finite() || !self.max[d].is_finite() {
                return Err(error("bounding box coordinates must be finite"));
            }
            if self.min[d] > self.max[d] {
                return Err(error("bounding box min must not exceed max"));
            }
        }
        Ok(())
    }

    fn contains_point(&self, point: [f64; D]) -> bool {
        for d in 0..D {
            if !(self.min[d] <= self.max[d] && point[d] >= self.min[d] && point[d] <= self.max[d]) {
                return false;
            }
        }
        true
    }

    fn intersects(&self, other: Self) -> bool {
        for d in 0..D {
            if !(self.min[d] <= self.max[d]
                && other.min[d] <= other.max[d]
                && self.min[d] <= other.max[d]
                && self.max[d] >= other.min[d])
            {
                return false;
            }
        }
        true
    }

    fn union(&self, other: Self) -> Self {
        let mut min = [0.0; D];
        let mut max = [0.0; D];
        for d in 0..D {
            min[d] = self.min[d].min(other.min[d]);
            max[d] = self.max[d].max(other.max[d]);
        }
        Self { min, max }
    }

    fn expand(&self, tol: f64) -> Self {
        let mut min = [0.0; D];
        let mut max = [0.0; D];
        for d in 0..D {
            min[d] = self.min[d] - tol;
            max[d] = self.max[d] + tol;
        }
        Self { min, max }
    }

    fn centroid(&self) -> [f64; D] {
        let mut c = [0.0; D];
        for d in 0..D {
            c[d] = 0.5 * self.min[d] + 0.5 * self.max[d];
        }
        c
    }

    fn diagonal(&self) -> f64 {
        let mut acc = 0.0_f64;
        for d in 0..D {
            acc = acc.hypot(self.max[d] - self.min[d]);
        }
        acc
    }
}

/// Two-dimensional axis-aligned bounding box.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Aabb2 {
    pub min: [f64; 2],
    pub max: [f64; 2],
}

impl Aabb2 {
    /// Construct and validate a 2D bounding box with finite coordinates and `min <= max`.
    pub fn new(min: [f64; 2], max: [f64; 2]) -> Result<Self> {
        let core = BoxCore::<2>::new(min, max)?;
        Ok(Self::from_core(core))
    }

    /// Construct the tight bounding box enclosing a non-empty slice of points.
    pub fn from_points(points: &[Point2]) -> Result<Self> {
        let core = BoxCore::<2>::from_points_iter(points.iter().map(|p| [p.x, p.y]))?;
        Ok(Self::from_core(core))
    }

    /// Return `true` if `p` lies inside or on the boundary of this box.
    pub fn contains_point(&self, p: Point2) -> bool {
        self.to_core().contains_point([p.x, p.y])
    }

    /// Return `true` if this box overlaps `other` (including touching faces/edges).
    pub fn intersects(&self, other: Aabb2) -> bool {
        self.to_core().intersects(other.to_core())
    }

    /// Return the tight bounding box enclosing both `self` and `other`.
    pub fn union(&self, other: Aabb2) -> Aabb2 {
        Self::from_core(self.to_core().union(other.to_core()))
    }

    /// Expand (or shrink if negative) every side of the box by `tol`.
    pub fn expand(&self, tol: f64) -> Aabb2 {
        Self::from_core(self.to_core().expand(tol))
    }

    fn to_core(self) -> BoxCore<2> {
        BoxCore {
            min: self.min,
            max: self.max,
        }
    }

    fn from_core(core: BoxCore<2>) -> Self {
        Self {
            min: core.min,
            max: core.max,
        }
    }
}

/// Three-dimensional axis-aligned bounding box.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Aabb3 {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl Aabb3 {
    /// Construct and validate a 3D bounding box with finite coordinates and `min <= max`.
    pub fn new(min: [f64; 3], max: [f64; 3]) -> Result<Self> {
        let core = BoxCore::<3>::new(min, max)?;
        Ok(Self::from_core(core))
    }

    /// Construct the tight bounding box enclosing a non-empty slice of points.
    pub fn from_points(points: &[Point3]) -> Result<Self> {
        let core = BoxCore::<3>::from_points_iter(points.iter().map(|p| [p.x, p.y, p.z]))?;
        Ok(Self::from_core(core))
    }

    /// Return `true` if `p` lies inside or on the boundary of this box.
    pub fn contains_point(&self, p: Point3) -> bool {
        self.to_core().contains_point([p.x, p.y, p.z])
    }

    /// Return `true` if this box overlaps `other` (including touching faces/edges).
    pub fn intersects(&self, other: Aabb3) -> bool {
        self.to_core().intersects(other.to_core())
    }

    /// Return the tight bounding box enclosing both `self` and `other`.
    pub fn union(&self, other: Aabb3) -> Aabb3 {
        Self::from_core(self.to_core().union(other.to_core()))
    }

    /// Expand (or shrink if negative) every side of the box by `tol`.
    pub fn expand(&self, tol: f64) -> Aabb3 {
        Self::from_core(self.to_core().expand(tol))
    }

    fn to_core(self) -> BoxCore<3> {
        BoxCore {
            min: self.min,
            max: self.max,
        }
    }

    fn from_core(core: BoxCore<3>) -> Self {
        Self {
            min: core.min,
            max: core.max,
        }
    }
}

#[derive(Debug, Clone)]
enum BvhNodeKind {
    Internal { left: usize, right: usize },
    Leaf { start: usize, len: usize },
}

#[derive(Debug, Clone)]
struct BvhNode<const D: usize> {
    bounds: BoxCore<D>,
    kind: BvhNodeKind,
}

/// Dimension-generic iterative BVH backing [`Bvh2`] and [`Bvh3`].
#[derive(Debug, Clone)]
struct BvhCore<const D: usize> {
    nodes: Vec<BvhNode<D>>,
    primitive_bounds: Vec<BoxCore<D>>,
    primitive_indices: Vec<usize>,
}

impl<const D: usize> BvhCore<D> {
    fn build(boxes: &[BoxCore<D>]) -> Result<Self> {
        if boxes.is_empty() {
            return Err(error("BVH cannot be built from an empty slice of boxes"));
        }
        let mut centroids = Vec::with_capacity(boxes.len());
        for b in boxes {
            b.validate()?;
            centroids.push(b.centroid());
        }

        let primitive_bounds = boxes.to_vec();
        let mut primitive_indices: Vec<usize> = (0..boxes.len()).collect();
        let mut nodes = Vec::with_capacity(boxes.len());
        nodes.push(BvhNode {
            bounds: boxes[0],
            kind: BvhNodeKind::Leaf { start: 0, len: 0 },
        });

        let mut stack: Vec<(usize, usize, usize)> = Vec::with_capacity(64);
        stack.push((0, 0, boxes.len()));

        while let Some((node_idx, start, end)) = stack.pop() {
            let mut node_bounds = primitive_bounds[primitive_indices[start]];
            let mut centroid_min = centroids[primitive_indices[start]];
            let mut centroid_max = centroid_min;
            for &prim_idx in &primitive_indices[start + 1..end] {
                node_bounds = node_bounds.union(primitive_bounds[prim_idx]);
                let c = centroids[prim_idx];
                for d in 0..D {
                    centroid_min[d] = centroid_min[d].min(c[d]);
                    centroid_max[d] = centroid_max[d].max(c[d]);
                }
            }
            nodes[node_idx].bounds = node_bounds;

            let count = end - start;
            if count <= LEAF_MAX_PRIMITIVES {
                nodes[node_idx].kind = BvhNodeKind::Leaf { start, len: count };
                continue;
            }

            let mut split_axis = 0;
            let mut max_span = centroid_max[0] - centroid_min[0];
            for d in 1..D {
                let span = centroid_max[d] - centroid_min[d];
                if span > max_span {
                    max_span = span;
                    split_axis = d;
                }
            }

            let local_mid = count / 2;
            primitive_indices[start..end].select_nth_unstable_by(local_mid, |&a, &b| {
                let ca = centroids[a][split_axis];
                let cb = centroids[b][split_axis];
                ca.partial_cmp(&cb)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
            let mid = start + local_mid;

            let left_idx = nodes.len();
            nodes.push(BvhNode {
                bounds: node_bounds,
                kind: BvhNodeKind::Leaf { start: 0, len: 0 },
            });
            let right_idx = nodes.len();
            nodes.push(BvhNode {
                bounds: node_bounds,
                kind: BvhNodeKind::Leaf { start: 0, len: 0 },
            });

            nodes[node_idx].kind = BvhNodeKind::Internal {
                left: left_idx,
                right: right_idx,
            };

            stack.push((right_idx, mid, end));
            stack.push((left_idx, start, mid));
        }

        Ok(Self {
            nodes,
            primitive_bounds,
            primitive_indices,
        })
    }

    fn query_aabb(&self, query: BoxCore<D>) -> Vec<usize> {
        let mut results = Vec::new();
        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);

        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx];
            if !node.bounds.intersects(query) {
                continue;
            }
            match node.kind {
                BvhNodeKind::Leaf { start, len } => {
                    for &prim_idx in &self.primitive_indices[start..start + len] {
                        if self.primitive_bounds[prim_idx].intersects(query) {
                            results.push(prim_idx);
                        }
                    }
                }
                BvhNodeKind::Internal { left, right } => {
                    stack.push(right);
                    stack.push(left);
                }
            }
        }

        results.sort_unstable();
        results.dedup();
        results
    }

    fn query_point(&self, point: [f64; D], tol: f64) -> Vec<usize> {
        if !tol.is_finite() || tol < 0.0 || point.iter().any(|v| !v.is_finite()) {
            return Vec::new();
        }
        let mut results = Vec::new();
        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);

        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx];
            if !node.bounds.expand(tol).contains_point(point) {
                continue;
            }
            match node.kind {
                BvhNodeKind::Leaf { start, len } => {
                    for &prim_idx in &self.primitive_indices[start..start + len] {
                        if self.primitive_bounds[prim_idx]
                            .expand(tol)
                            .contains_point(point)
                        {
                            results.push(prim_idx);
                        }
                    }
                }
                BvhNodeKind::Internal { left, right } => {
                    stack.push(right);
                    stack.push(left);
                }
            }
        }

        results.sort_unstable();
        results.dedup();
        results
    }

    fn len(&self) -> usize {
        self.primitive_bounds.len()
    }

    fn root_bounds(&self) -> BoxCore<D> {
        self.nodes[0].bounds
    }
}

/// Two-dimensional bounding volume hierarchy (BVH) over axis-aligned boxes.
#[derive(Debug, Clone)]
pub struct Bvh2 {
    core: BvhCore<2>,
}

impl Bvh2 {
    /// Build a 2D BVH using top-down median splits along the longest centroid axis.
    pub fn build(boxes: &[Aabb2]) -> Result<Self> {
        let raw: Vec<BoxCore<2>> = boxes.iter().map(|b| b.to_core()).collect();
        Ok(Self {
            core: BvhCore::build(&raw)?,
        })
    }

    /// Build a BVH over the cell bounding boxes of a [`Mesh2`].
    ///
    /// Returned candidate indices match `CellId(index)`.
    pub fn from_mesh2(mesh: &Mesh2) -> Result<Self> {
        let mut boxes = Vec::with_capacity(mesh.cells().len());
        for i in 0..mesh.cells().len() {
            let pts = mesh.cell_points(CellId(i))?;
            boxes.push(Aabb2::from_points(&pts)?);
        }
        Self::build(&boxes)
    }

    /// Build a BVH over the cell bounding boxes of a [`QuadMesh`].
    ///
    /// Returned candidate indices match `CellId(index)`.
    pub fn from_quad_mesh(mesh: &QuadMesh) -> Result<Self> {
        let mut boxes = Vec::with_capacity(mesh.cells().len());
        for i in 0..mesh.cells().len() {
            let pts = mesh.cell_points(CellId(i))?;
            boxes.push(Aabb2::from_points(&pts)?);
        }
        Self::build(&boxes)
    }

    /// Return sorted unique primitive indices whose bounding boxes expanded by `tol`
    /// contain `p`. Returns an empty vector if `p` is non-finite or `tol < 0`.
    pub fn query_point(&self, p: Point2, tol: f64) -> Vec<usize> {
        self.core.query_point([p.x, p.y], tol)
    }

    /// Return sorted unique primitive indices whose bounding boxes intersect `query`.
    pub fn query_aabb(&self, query: Aabb2) -> Vec<usize> {
        self.core.query_aabb(query.to_core())
    }

    /// Number of primitives indexed by this BVH.
    pub fn len(&self) -> usize {
        self.core.len()
    }

    /// Return `true` if this BVH contains zero primitives (always `false` for built trees).
    pub fn is_empty(&self) -> bool {
        self.core.len() == 0
    }

    /// Root bounding box enclosing all indexed primitives.
    pub fn bounds(&self) -> Aabb2 {
        Aabb2::from_core(self.core.root_bounds())
    }
}

/// Three-dimensional bounding volume hierarchy (BVH) over axis-aligned boxes.
#[derive(Debug, Clone)]
pub struct Bvh3 {
    core: BvhCore<3>,
}

impl Bvh3 {
    /// Build a 3D BVH using top-down median splits along the longest centroid axis.
    pub fn build(boxes: &[Aabb3]) -> Result<Self> {
        let raw: Vec<BoxCore<3>> = boxes.iter().map(|b| b.to_core()).collect();
        Ok(Self {
            core: BvhCore::build(&raw)?,
        })
    }

    /// Build a BVH over the cell bounding boxes of a [`TetMesh`].
    ///
    /// Returned candidate indices match `CellId(index)`.
    pub fn from_tet_mesh(mesh: &TetMesh) -> Result<Self> {
        let mut boxes = Vec::with_capacity(mesh.cells().len());
        for i in 0..mesh.cells().len() {
            let pts = mesh.cell_points(CellId(i))?;
            boxes.push(Aabb3::from_points(&pts)?);
        }
        Self::build(&boxes)
    }

    /// Build a BVH over the cell bounding boxes of a [`HexMesh`].
    ///
    /// Returned candidate indices match `CellId(index)`.
    pub fn from_hex_mesh(mesh: &HexMesh) -> Result<Self> {
        let mut boxes = Vec::with_capacity(mesh.cells().len());
        for i in 0..mesh.cells().len() {
            let pts = mesh.cell_points(CellId(i))?;
            boxes.push(Aabb3::from_points(&pts)?);
        }
        Self::build(&boxes)
    }

    /// Return sorted unique primitive indices whose bounding boxes expanded by `tol`
    /// contain `p`. Returns an empty vector if `p` is non-finite or `tol < 0`.
    pub fn query_point(&self, p: Point3, tol: f64) -> Vec<usize> {
        self.core.query_point([p.x, p.y, p.z], tol)
    }

    /// Return sorted unique primitive indices whose bounding boxes intersect `query`.
    pub fn query_aabb(&self, query: Aabb3) -> Vec<usize> {
        self.core.query_aabb(query.to_core())
    }

    /// Number of primitives indexed by this BVH.
    pub fn len(&self) -> usize {
        self.core.len()
    }

    /// Return `true` if this BVH contains zero primitives (always `false` for built trees).
    pub fn is_empty(&self) -> bool {
        self.core.len() == 0
    }

    /// Root bounding box enclosing all indexed primitives.
    pub fn bounds(&self) -> Aabb3 {
        Aabb3::from_core(self.core.root_bounds())
    }
}

/// Cached geometry of a single triangle cell for fast barycentric containment checks.
#[derive(Debug, Clone, Copy)]
struct CachedTriangle {
    points: [Point2; 3],
    affine: AffineTriangle,
}

impl CachedTriangle {
    fn new(points: [Point2; 3]) -> Result<Self> {
        let affine = AffineTriangle::new(points)?;
        Ok(Self { points, affine })
    }

    fn barycentric(&self, p: Point2) -> Result<[f64; 3]> {
        let [a, b, c] = self.points;
        let det = self.affine.determinant();
        let dx = p.x - a.x;
        let dy = p.y - a.y;
        let l1 = (dx * (c.y - a.y) - dy * (c.x - a.x)) / det;
        let l2 = ((b.x - a.x) * dy - (b.y - a.y) * dx) / det;
        let bary = [1.0 - l1 - l2, l1, l2];
        if bary.iter().any(|v| !v.is_finite()) {
            return Err(error("nonfinite barycentric coordinates"));
        }
        Ok(bary)
    }
}

/// A Lagrangian particle tracked on a 2D triangle mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Particle2d {
    pub id: usize,
    pub position: Point2,
    pub cell: Option<CellId>,
    pub property: f64,
}

/// Manages and advects 2D Lagrangian particles over a [`Mesh2`] using BVH lookup.
#[derive(Debug, Clone)]
pub struct ParticleHandler2d {
    bvh: Bvh2,
    cells: Vec<CachedTriangle>,
    max_cell_diameter: f64,
    particles: Vec<Particle2d>,
}

impl ParticleHandler2d {
    /// Construct a particle handler bound to `mesh`, building its cell BVH and
    /// caching affine triangle geometry.
    pub fn new(mesh: &Mesh2) -> Result<Self> {
        let bvh = Bvh2::from_mesh2(mesh)?;
        let n_cells = mesh.cells().len();
        let mut cells = Vec::with_capacity(n_cells);
        let mut max_cell_diameter = 0.0_f64;

        for i in 0..n_cells {
            let pts = mesh.cell_points(CellId(i))?;
            let cached = CachedTriangle::new(pts)?;
            let cell_box = Aabb2::from_points(&pts)?;
            max_cell_diameter = max_cell_diameter.max(cell_box.to_core().diagonal());
            cells.push(cached);
        }

        Ok(Self {
            bvh,
            cells,
            max_cell_diameter,
            particles: Vec::new(),
        })
    }

    /// Insert a particle with initial `position` and scalar `property`.
    ///
    /// Locates the containing cell via [`Bvh2`] (`cell` is `None` if outside the
    /// mesh) and returns the assigned particle `id`.
    pub fn insert(&mut self, position: Point2, property: f64) -> Result<usize> {
        if !position.x.is_finite() || !position.y.is_finite() || !property.is_finite() {
            return Err(error("particle position and property must be finite"));
        }
        let id = self.particles.len();
        let cell = self.locate_cell(position, DEFAULT_LOCATE_TOL);
        self.particles.push(Particle2d {
            id,
            position,
            cell,
            property,
        });
        Ok(id)
    }

    /// Advance all particles by one 2nd-order Runge-Kutta (midpoint) step of
    /// size `dt` under `velocity`, relocate each particle's `CellId` via `Bvh2`
    /// (`None` if exited domain), and return the count of particles remaining
    /// inside the domain.
    pub fn advect_rk2<V: Fn(Point2) -> [f64; 2]>(&mut self, velocity: V, dt: f64) -> Result<usize> {
        if !dt.is_finite() {
            return Err(error("time step dt must be finite"));
        }

        let mut next_states = Vec::with_capacity(self.particles.len());
        let mut inside_count = 0usize;

        for particle in &self.particles {
            let k1 = velocity(particle.position);
            if !k1[0].is_finite() || !k1[1].is_finite() {
                return Err(error("particle velocity must be finite"));
            }
            let midpoint = Point2::new(
                particle.position.x + 0.5 * dt * k1[0],
                particle.position.y + 0.5 * dt * k1[1],
            )?;
            let k2 = velocity(midpoint);
            if !k2[0].is_finite() || !k2[1].is_finite() {
                return Err(error("particle velocity must be finite"));
            }
            let next_pos = Point2::new(
                particle.position.x + dt * k2[0],
                particle.position.y + dt * k2[1],
            )?;
            let next_cell = self.locate_cell(next_pos, DEFAULT_LOCATE_TOL);
            if next_cell.is_some() {
                inside_count += 1;
            }
            next_states.push((next_pos, next_cell));
        }

        for (particle, (next_pos, next_cell)) in self.particles.iter_mut().zip(next_states) {
            particle.position = next_pos;
            particle.cell = next_cell;
        }

        Ok(inside_count)
    }

    /// Read-only slice of all tracked particles in insertion order.
    pub fn particles(&self) -> &[Particle2d] {
        &self.particles
    }

    /// Locate the cell containing `p` using dimensionless barycentric tolerance `tol >= 0`.
    ///
    /// Exact numerical containment (`λ_i >= 0`) is preferred over a tolerance-only
    /// match (`λ_i >= -tol`), breaking ties by lowest [`CellId`] in mesh order.
    /// Returns `None` if `p` is outside the mesh or inputs are invalid.
    pub fn locate_cell(&self, p: Point2, tol: f64) -> Option<CellId> {
        if !p.x.is_finite() || !p.y.is_finite() || !tol.is_finite() || tol < 0.0 {
            return None;
        }

        // Scale the physical AABB search padding by cell diameter so tolerance-only
        // boundary matches are never pruned before the exact barycentric test.
        let scale = self.max_cell_diameter.max(1.0);
        let query_tol = if tol == 0.0 {
            1e-14 * scale
        } else {
            let scaled = tol * scale + 1e-14 * scale;
            if scaled.is_finite() {
                scaled
            } else {
                f64::MAX * 0.25
            }
        };

        let mut approximate = None;
        for idx in self.bvh.query_point(p, query_tol) {
            let bary = match self.cells[idx].barycentric(p) {
                Ok(b) => b,
                Err(_) => continue,
            };
            if bary.iter().all(|&v| v >= 0.0) {
                return Some(CellId(idx));
            }
            if approximate.is_none() && bary.iter().all(|&v| v >= -tol) {
                approximate = Some(CellId(idx));
            }
        }
        approximate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aabb_basic_operations() {
        let a = Aabb2::new([0.0, 0.0], [1.0, 2.0]).unwrap();
        let b = Aabb2::new([1.0, 1.0], [3.0, 4.0]).unwrap();
        assert!(a.contains_point(Point2 { x: 0.5, y: 1.5 }));
        assert!(a.contains_point(Point2 { x: 1.0, y: 2.0 }));
        assert!(!a.contains_point(Point2 { x: 1.1, y: 1.0 }));
        assert!(a.intersects(b));
        assert_eq!(a.union(b), Aabb2::new([0.0, 0.0], [3.0, 4.0]).unwrap());
        assert_eq!(a.expand(0.5), Aabb2::new([-0.5, -0.5], [1.5, 2.5]).unwrap());

        let c = Aabb3::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]).unwrap();
        let d = Aabb3::new([2.0, 0.0, 0.0], [3.0, 1.0, 1.0]).unwrap();
        assert!(!c.intersects(d));
        assert!(c.expand(0.5).intersects(d.expand(0.5)));
        assert!(c.contains_point(Point3 {
            x: 0.5,
            y: 0.5,
            z: 0.5
        }));
    }

    #[test]
    fn deep_coincident_centroids_build_and_query_without_overflow() {
        let mut boxes = Vec::with_capacity(2000);
        for i in 0..2000 {
            let half = 0.001 * ((i % 100) + 1) as f64;
            boxes.push(Aabb2::new([-half, -half], [half, half]).unwrap());
        }
        let bvh = Bvh2::build(&boxes).unwrap();
        let hits = bvh.query_point(Point2 { x: 0.0, y: 0.0 }, 0.0);
        assert_eq!(hits.len(), 2000);
        assert_eq!(hits[0], 0);
        assert_eq!(hits[1999], 1999);
    }
}
