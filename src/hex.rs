//! General Q1 hexahedral geometry and conforming hex meshes (RFC-0007 / ADR-0010).
//!
//! Reference coordinates live on `[0,1]^3`, matching the
//! [`line_degree_5`](crate::quadrature::line_degree_5) and
//! [`hex_degree_5`](crate::quadrature::hex_degree_5) tensor rules, the
//! `ξ=η=ζ=½` child split and the `(½,½)` face-centre convention. The classical
//! Q1 form `N_i = ⅛(1±ξ')(1±η')(1±ζ')` on `[-1,1]^3` is the same tensor-product
//! family under `ξ' = 2ξ - 1`; on `[0,1]^3` each factor is `ξ_k` or `1 - ξ_k`.
//!
//! Vertices use the deal.II / VTK canonical order: the bottom face (`ζ=0`)
//! counterclockwise seen from `+z`, then the top face (`ζ=1`) in the same
//! pattern:
//!
//! ```text
//!   0 = (0,0,0)   1 = (1,0,0)   2 = (1,1,0)   3 = (0,1,0)
//!   4 = (0,0,1)   5 = (1,0,1)   6 = (1,1,1)   7 = (0,1,1)
//! ```
//!
//! Faces are outward-oriented by the right-hand rule and edges are canonical
//! endpoint pairs; both tables are public immutable topology, not cached mesh
//! state.
//!
//! **Sampled positivity is not a certificate.** The Jacobian determinant is
//! checked at all eight corners, six face centres and 27 Gauss points only. It
//! can be non-positive between samples, so global injectivity is not proved.
//! Geometric conformity and non-overlap of caller-supplied meshes remain caller
//! obligations. Faces may be non-planar; no planarity restriction is applied.
//! On a warped face the area density and the outward normal vary from point to
//! point, so a future estimator cannot reuse a flat-face closed form: the
//! private `warped_face_geometry` helper below returns sampled data at four
//! dyadic sub-quad centres, not an exact surface integral.

use crate::base::Point3;
use crate::grid::{CellId, VertexId};
pub use crate::hex_refinement::UniformRefinement;
use crate::{error, Result};
use std::collections::{BTreeMap, BTreeSet};

/// The eight canonical reference corners, indexed as documented in the module.
pub const REFERENCE_CORNERS: [Point3; 8] = [
    Point3 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    },
    Point3 {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    },
    Point3 {
        x: 1.0,
        y: 1.0,
        z: 0.0,
    },
    Point3 {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    },
    Point3 {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    },
    Point3 {
        x: 1.0,
        y: 0.0,
        z: 1.0,
    },
    Point3 {
        x: 1.0,
        y: 1.0,
        z: 1.0,
    },
    Point3 {
        x: 0.0,
        y: 1.0,
        z: 1.0,
    },
];

/// Six canonical faces as local vertex indices, outward-oriented so that
/// `cross(v1 - v0, v2 - v0)` points out of a positively oriented cell.
pub const HEX_FACE_VERTICES: [[usize; 4]; 6] = [
    [0, 4, 7, 3], // xi = 0, outward -x
    [1, 2, 6, 5], // xi = 1, outward +x
    [0, 1, 5, 4], // eta = 0, outward -y
    [3, 7, 6, 2], // eta = 1, outward +y
    [0, 3, 2, 1], // zeta = 0, outward -z
    [4, 5, 6, 7], // zeta = 1, outward +z
];

/// Twelve canonical edges as local vertex index pairs.
pub const HEX_EDGE_VERTICES: [[usize; 2]; 12] = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 4],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
];

/// Scale factor used for the epsilon-relative geometric guards, following
/// `triangle_determinant` and `BilinearMap::new`.
const GEOMETRY_EPS_FACTOR: f64 = 64.0;

fn point(coordinates: [f64; 3]) -> Point3 {
    Point3 {
        x: coordinates[0],
        y: coordinates[1],
        z: coordinates[2],
    }
}

fn coordinate(p: Point3, axis: usize) -> f64 {
    match axis {
        0 => p.x,
        1 => p.y,
        _ => p.z,
    }
}

fn is_finite(p: Point3) -> bool {
    p.x.is_finite() && p.y.is_finite() && p.z.is_finite()
}

fn sub(a: Point3, b: Point3) -> [f64; 3] {
    [a.x - b.x, a.y - b.y, a.z - b.z]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn check_reference(reference: Point3) -> Result<()> {
    if !is_finite(reference) {
        return Err(error("reference point coordinates must be finite"));
    }
    Ok(())
}

/// The eight Q1 shape functions in canonical vertex order, on `[0,1]^3`.
/// They sum to one and satisfy `N_i(R_j) = δ_ij` at the reference corners.
pub fn shape_values(p: Point3) -> [f64; 8] {
    let mut values = [0.0; 8];
    for (i, corner) in REFERENCE_CORNERS.iter().enumerate() {
        let sx = if corner.x == 1.0 { p.x } else { 1.0 - p.x };
        let sy = if corner.y == 1.0 { p.y } else { 1.0 - p.y };
        let sz = if corner.z == 1.0 { p.z } else { 1.0 - p.z };
        values[i] = sx * sy * sz;
    }
    values
}

/// Reference gradients `dN_i/d(ξ,η,ζ)` in canonical vertex order.
pub fn reference_gradients(p: Point3) -> [[f64; 3]; 8] {
    let reference = [p.x, p.y, p.z];
    let mut gradients = [[0.0; 3]; 8];
    for (i, corner) in REFERENCE_CORNERS.iter().enumerate() {
        let upper = [corner.x == 1.0, corner.y == 1.0, corner.z == 1.0];
        for axis in 0..3 {
            let mut factor = 1.0;
            for other in 0..3 {
                if other != axis {
                    factor *= if upper[other] {
                        reference[other]
                    } else {
                        1.0 - reference[other]
                    };
                }
            }
            gradients[i][axis] = if upper[axis] { factor } else { -factor };
        }
    }
    gradients
}

/// A validated general trilinearly mapped hexahedron.
///
/// Validation rejects nonfinite coordinates, collapsed edges, flat or inward
/// faces and a non-positive determinant at the sampled points documented in
/// the module header. It does not restrict faces to planes.
#[derive(Debug, Clone, Copy)]
pub struct TrilinearHex {
    vertices: [Point3; 8],
}

impl TrilinearHex {
    /// Construct and validate a trilinear hex from eight canonical vertices.
    pub fn new(vertices: [Point3; 8]) -> Result<Self> {
        validate_geometry(&vertices)?;
        Ok(Self { vertices })
    }

    /// The eight physical vertices in canonical order.
    pub fn vertices(&self) -> &[Point3; 8] {
        &self.vertices
    }

    /// Evaluate `F(ξ,η,ζ) = Σ N_i v_i` at a finite reference point.
    /// Finite extrapolation outside `[0,1]^3` is allowed; positivity is only
    /// established on the reference cube.
    pub fn map(&self, reference: Point3) -> Result<Point3> {
        check_reference(reference)?;
        let values = shape_values(reference);
        let mut mapped = [0.0; 3];
        for (i, vertex) in self.vertices.iter().enumerate() {
            for axis in 0..3 {
                mapped[axis] += values[i] * coordinate(*vertex, axis);
            }
        }
        let mapped = point(mapped);
        if !is_finite(mapped) {
            return Err(error("nonfinite hex map result"));
        }
        Ok(mapped)
    }

    /// Jacobian with physical rows `(x,y,z)` and reference columns `(ξ,η,ζ)`.
    pub fn jacobian(&self, reference: Point3) -> Result<[[f64; 3]; 3]> {
        check_reference(reference)?;
        let gradients = reference_gradients(reference);
        let mut jacobian = [[0.0; 3]; 3];
        for (i, vertex) in self.vertices.iter().enumerate() {
            for axis in 0..3 {
                for column in 0..3 {
                    jacobian[axis][column] += gradients[i][column] * coordinate(*vertex, axis);
                }
            }
        }
        if jacobian.iter().flatten().any(|value| !value.is_finite()) {
            return Err(error("nonfinite hex Jacobian"));
        }
        Ok(jacobian)
    }

    /// Determinant of the Jacobian at a finite reference point.
    pub fn determinant(&self, reference: Point3) -> Result<f64> {
        let j = self.jacobian(reference)?;
        let determinant = j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1])
            - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0])
            + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]);
        if !determinant.is_finite() {
            return Err(error("nonfinite hex Jacobian determinant"));
        }
        Ok(determinant)
    }
}

/// Sampled `(unit_normal, area)` of a warped Q1 face `[c0, c1, c2, c3]` in
/// outward-consistent vertex order (the canonical `HEX_FACE_VERTICES` cycle).
///
/// The bilinear face map is sampled at the centres of its four dyadic Q1
/// sub-quads. Each sample contributes a local area `|F_s × F_t| / 4` and an
/// outward normal `F_s × F_t / |F_s × F_t|`. `area` is the sum of the four
/// local areas; `unit_normal` is their area-weighted mean, renormalized to
/// unit length. On a non-planar face both the area density and the normal
/// vary between sub-quads, so this is **sampled data at four locations**, not
/// an exact integral of the surface and not a pointwise normal field. A
/// future estimator must sample a split face rather than reuse a flat-face
/// closed form; the helper stays private to this module (no public geometry
/// seam and no estimator in plan 007).
fn warped_face_geometry(face: [Point3; 4]) -> Result<([f64; 3], f64)> {
    if face.iter().any(|p| !is_finite(*p)) {
        return Err(error("hex face coordinates must be finite"));
    }
    let mut scale: f64 = 0.0;
    for i in 0..4 {
        let edge = sub(face[i], face[(i + 1) % 4]);
        scale = scale.max(dot(edge, edge));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(error("hex has a flat or degenerate face"));
    }
    let tolerance = GEOMETRY_EPS_FACTOR * f64::EPSILON * scale;

    let mut normal_sum = [0.0; 3];
    let mut area = 0.0;
    // Each sample is the centre of one of the four dyadic Q1 sub-quads: the
    // weights 1/4 turn |F_s × F_t| into that sub-quad's area. Summing the raw
    // cross products already gives the area-weighted mean normal direction.
    for &(s, t) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)].iter() {
        let mut ds = [0.0; 3];
        let mut dt = [0.0; 3];
        for axis in 0..3 {
            ds[axis] = (1.0 - t) * (coordinate(face[1], axis) - coordinate(face[0], axis))
                + t * (coordinate(face[2], axis) - coordinate(face[3], axis));
            dt[axis] = (1.0 - s) * (coordinate(face[3], axis) - coordinate(face[0], axis))
                + s * (coordinate(face[2], axis) - coordinate(face[1], axis));
        }
        let sample_normal = cross(ds, dt);
        let length = dot(sample_normal, sample_normal).sqrt();
        if !length.is_finite() || length <= tolerance {
            return Err(error("hex has a flat or degenerate face"));
        }
        area += 0.25 * length;
        for axis in 0..3 {
            normal_sum[axis] += sample_normal[axis];
        }
    }
    let length = dot(normal_sum, normal_sum).sqrt();
    if !length.is_finite() || length <= tolerance || !area.is_finite() || area <= 0.0 {
        return Err(error("hex has a flat or degenerate face"));
    }
    Ok((
        [
            normal_sum[0] / length,
            normal_sum[1] / length,
            normal_sum[2] / length,
        ],
        area,
    ))
}

fn validate_geometry(vertices: &[Point3; 8]) -> Result<()> {
    if vertices.iter().any(|vertex| !is_finite(*vertex)) {
        return Err(error("hex coordinates must be finite"));
    }

    let mut edge_squared = [0.0; 12];
    let mut max_edge_squared: f64 = 0.0;
    for (index, edge) in HEX_EDGE_VERTICES.iter().enumerate() {
        let difference = sub(vertices[edge[0]], vertices[edge[1]]);
        let length2 = dot(difference, difference);
        if !length2.is_finite() {
            return Err(error("hex edge length must be finite"));
        }
        edge_squared[index] = length2;
        max_edge_squared = max_edge_squared.max(length2);
    }
    if max_edge_squared <= 0.0 {
        return Err(error("hex has zero-length edges"));
    }
    let edge_tolerance = GEOMETRY_EPS_FACTOR * f64::EPSILON * max_edge_squared;
    if edge_squared
        .iter()
        .any(|length2| *length2 <= edge_tolerance)
    {
        return Err(error("hex has a zero-length or collapsed edge"));
    }

    // For a trilinear map the centre is the arithmetic mean of the vertices.
    let mut centre = [0.0; 3];
    for vertex in vertices.iter() {
        for axis in 0..3 {
            centre[axis] += coordinate(*vertex, axis) / 8.0;
        }
    }
    let centre = point(centre);

    for face in HEX_FACE_VERTICES.iter() {
        let corners = [
            vertices[face[0]],
            vertices[face[1]],
            vertices[face[2]],
            vertices[face[3]],
        ];
        // One sampled face-area/normal path for validation and for the future
        // split-face seam: the helper rejects nonfinite and degenerate faces.
        let (normal, area) = warped_face_geometry(corners)?;
        if !area.is_finite() || area <= 0.0 {
            return Err(error("hex has a flat or degenerate face"));
        }
        let mut face_centre = [0.0; 3];
        for axis in 0..3 {
            for corner in corners.iter() {
                face_centre[axis] += coordinate(*corner, axis) / 4.0;
            }
        }
        let outward = dot(normal, sub(point(face_centre), centre));
        if !outward.is_finite() || outward <= 0.0 {
            return Err(error("hex cell orientation is inverted"));
        }
    }

    let cell = TrilinearHex {
        vertices: *vertices,
    };
    let scale = max_edge_squared.sqrt().powi(3);
    let tolerance = GEOMETRY_EPS_FACTOR * f64::EPSILON * scale;

    let mut samples = Vec::with_capacity(41);
    samples.extend_from_slice(&REFERENCE_CORNERS);
    for face in HEX_FACE_VERTICES.iter() {
        let mut centre = [0.0; 3];
        for &local in face.iter() {
            for axis in 0..3 {
                centre[axis] += coordinate(REFERENCE_CORNERS[local], axis) / 4.0;
            }
        }
        samples.push(point(centre));
    }
    // Reuse the public tensor rule so only one 27-point body exists.
    for quadrature_point in crate::quadrature::hex_degree_5().iter() {
        samples.push(quadrature_point.point);
    }
    for reference in samples {
        let determinant = cell.determinant(reference)?;
        if !determinant.is_finite() || determinant <= tolerance {
            return Err(error("hex has non-positive sampled Jacobian determinant"));
        }
    }
    Ok(())
}

fn opposite_cycle(a: [VertexId; 4], b: [VertexId; 4]) -> bool {
    let reversed = [a[0], a[3], a[2], a[1]];
    for shift in 0..4 {
        if b == [
            reversed[shift],
            reversed[(shift + 1) % 4],
            reversed[(shift + 2) % 4],
            reversed[(shift + 3) % 4],
        ] {
            return true;
        }
    }
    false
}

/// Immutable conforming mesh of trilinearly mapped hexahedra. IDs belong only
/// to this mesh; geometric conformity and non-overlap are caller obligations.
#[derive(Debug, Clone)]
pub struct HexMesh {
    vertices: Vec<Point3>,
    cells: Vec<[VertexId; 8]>,
    boundary_faces: Vec<[VertexId; 4]>,
    boundary_edges: Vec<[VertexId; 2]>,
    boundary_vertices: Vec<VertexId>,
}

impl HexMesh {
    /// Validate every vertex index, duplicate cell and cell geometry, then
    /// derive outward boundary faces, boundary edges and boundary vertices.
    pub fn new(vertices: Vec<Point3>, cells: Vec<[VertexId; 8]>) -> Result<Self> {
        if vertices.is_empty() || cells.is_empty() {
            return Err(error("mesh must contain vertices and cells"));
        }
        if vertices.iter().any(|vertex| !is_finite(*vertex)) {
            return Err(error("mesh coordinates must be finite"));
        }
        let mut used = vec![false; vertices.len()];
        let mut unique = BTreeSet::new();
        let mut faces = BTreeMap::<[VertexId; 4], (usize, [VertexId; 4])>::new();
        let mut edges = BTreeMap::<(VertexId, VertexId), (usize, [VertexId; 2])>::new();

        for cell in &cells {
            if cell.iter().any(|vertex| vertex.0 >= vertices.len()) {
                return Err(error("cell vertex index out of bounds"));
            }
            let mut sorted = *cell;
            sorted.sort();
            if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(error("repeated cell vertex"));
            }
            if !unique.insert(sorted) {
                return Err(error("duplicate cell"));
            }
            let mut points = [Point3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            }; 8];
            for i in 0..8 {
                points[i] = vertices[cell[i].0];
            }
            TrilinearHex::new(points)?;
            for vertex in cell {
                used[vertex.0] = true;
            }
            for face in HEX_FACE_VERTICES.iter() {
                let oriented = [cell[face[0]], cell[face[1]], cell[face[2]], cell[face[3]]];
                let mut key = oriented;
                key.sort();
                let entry = faces.entry(key).or_insert((0, oriented));
                entry.0 += 1;
                if entry.0 > 2 {
                    return Err(error("non-manifold hex face"));
                }
                if entry.0 == 2 && !opposite_cycle(entry.1, oriented) {
                    return Err(error("inconsistent orientation across shared hex face"));
                }
            }
            for edge in HEX_EDGE_VERTICES.iter() {
                let a = cell[edge[0]];
                let b = cell[edge[1]];
                let key = if a < b { (a, b) } else { (b, a) };
                // In 3D an edge may be shared by more than two cells; count
                // incidences only to identify boundary edges below.
                let entry = edges.entry(key).or_insert((0, [a, b]));
                entry.0 += 1;
            }
        }
        if used.iter().any(|is_used| !is_used) {
            return Err(error("mesh has unused vertices"));
        }

        let boundary_faces: Vec<[VertexId; 4]> = faces
            .values()
            .filter(|(count, _)| *count == 1)
            .map(|(_, face)| *face)
            .collect();
        let boundary_edges: Vec<[VertexId; 2]> = edges
            .values()
            .filter(|(count, _)| *count == 1)
            .map(|(_, edge)| *edge)
            .collect();
        let boundary_vertices = boundary_faces
            .iter()
            .flat_map(|face| face.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        Ok(Self {
            vertices,
            cells,
            boundary_faces,
            boundary_edges,
            boundary_vertices,
        })
    }

    /// Uniform `n × n × n` grid of axis-aligned unit-cube hexes.
    pub fn unit_cube(n: usize) -> Result<Self> {
        if n == 0 {
            return Err(error("subdivision count must be positive"));
        }
        let side = n
            .checked_add(1)
            .ok_or_else(|| error("mesh size overflow"))?;
        let vertex_count = side
            .checked_mul(side)
            .and_then(|value| value.checked_mul(side))
            .ok_or_else(|| error("mesh size overflow"))?;
        let cell_count = n
            .checked_mul(n)
            .and_then(|value| value.checked_mul(n))
            .ok_or_else(|| error("mesh size overflow"))?;

        let mut vertices = Vec::with_capacity(vertex_count);
        for k in 0..side {
            for j in 0..side {
                for i in 0..side {
                    vertices.push(Point3 {
                        x: i as f64 / n as f64,
                        y: j as f64 / n as f64,
                        z: k as f64 / n as f64,
                    });
                }
            }
        }
        let index = |i: usize, j: usize, k: usize| VertexId((k * side + j) * side + i);
        let mut cells = Vec::with_capacity(cell_count);
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    cells.push([
                        index(i, j, k),
                        index(i + 1, j, k),
                        index(i + 1, j + 1, k),
                        index(i, j + 1, k),
                        index(i, j, k + 1),
                        index(i + 1, j, k + 1),
                        index(i + 1, j + 1, k + 1),
                        index(i, j + 1, k + 1),
                    ]);
                }
            }
        }
        Self::new(vertices, cells)
    }

    pub fn vertices(&self) -> &[Point3] {
        &self.vertices
    }

    pub fn cells(&self) -> &[[VertexId; 8]] {
        &self.cells
    }

    /// Outward-oriented boundary faces; the position is a boundary face ID.
    pub fn boundary_faces(&self) -> &[[VertexId; 4]] {
        &self.boundary_faces
    }

    /// Boundary edges in the canonical direction of their owning cell.
    pub fn boundary_edges(&self) -> &[[VertexId; 2]] {
        &self.boundary_edges
    }

    pub fn boundary_vertices(&self) -> &[VertexId] {
        &self.boundary_vertices
    }

    pub fn cell_points(&self, id: CellId) -> Result<[Point3; 8]> {
        let cell = self
            .cells
            .get(id.0)
            .ok_or_else(|| error("cell index out of bounds"))?;
        let mut points = [Point3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }; 8];
        for i in 0..8 {
            points[i] = self.vertices[cell[i].0];
        }
        Ok(points)
    }

    /// Outward-oriented canonical faces of one cell, in `HEX_FACE_VERTICES` order.
    pub fn cell_faces(&self, id: CellId) -> Result<[[VertexId; 4]; 6]> {
        let cell = self
            .cells
            .get(id.0)
            .ok_or_else(|| error("cell index out of bounds"))?;
        let mut faces = [[VertexId(0); 4]; 6];
        for (f, local) in HEX_FACE_VERTICES.iter().enumerate() {
            for i in 0..4 {
                faces[f][i] = cell[local[i]];
            }
        }
        Ok(faces)
    }

    /// Canonical edges of one cell, in `HEX_EDGE_VERTICES` order.
    pub fn cell_edges(&self, id: CellId) -> Result<[[VertexId; 2]; 12]> {
        let cell = self
            .cells
            .get(id.0)
            .ok_or_else(|| error("cell index out of bounds"))?;
        let mut edges = [[VertexId(0); 2]; 12];
        for (e, local) in HEX_EDGE_VERTICES.iter().enumerate() {
            for i in 0..2 {
                edges[e][i] = cell[local[i]];
            }
        }
        Ok(edges)
    }

    /// Validated trilinear geometry of one cell.
    pub fn hex(&self, id: CellId) -> Result<TrilinearHex> {
        TrilinearHex::new(self.cell_points(id)?)
    }
}
