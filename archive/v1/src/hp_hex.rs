//! Variable-order `hp` finite elements for 3D `Q_p` hexahedra.
//!
//! Each cell of a conforming `HexMesh` may carry its own polynomial degree
//! `p_K >= 1`. Across any shared edge or face where incident cells carry
//! differing degrees, exact `C^0` conformity is enforced via `AffineConstraints`:
//! - On each shared edge, the lowest degree `min_p` among all incident cells
//!   owns the `min_p - 1` master interior edge DoFs, and every incident cell
//!   with `p > min_p` allocates `p - 1` slave interior edge DoFs constrained to
//!   the 1D Gauss-Lobatto Lagrange interpolation of the master edge DoFs.
//! - On each shared face, the lowest degree `min_p` among the incident cells
//!   owns the `(min_p - 1)^2` master interior face DoFs in the first
//!   lowest-degree owner's cyclic frame. A neighbour with `p == min_p` shares
//!   those face DoFs with exact 2D dihedral orientation alignment, while a
//!   neighbour with `p > min_p` allocates `(p - 1)^2` slave interior face DoFs
//!   constrained to the 2D tensor-product Gauss-Lobatto Lagrange interpolation
//!   of the `(min_p + 1)^2` master face DoFs (resolving any lower-degree shared
//!   edges onto their master edge DoFs).
//!
//! Conceptually aligned with deal.II's `hp::FECollection` / `hp` constraints,
//! implemented from first principles under ADR-0002 with zero external
//! dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::Point3;
use crate::constraints::AffineConstraints;
use crate::grid::VertexId;
use crate::hex::{HexMesh, TrilinearHex, HEX_EDGE_VERTICES, HEX_FACE_VERTICES};
use crate::high_order::{gauss_legendre_1d, FeQ3d, Lagrange1d};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::quadrature::LineQuadraturePoint;
use crate::{error, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::convert::TryFrom;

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

fn bilinear_quad_3d(corners: &[Point3; 4], ta: f64, tb: f64) -> Result<Point3> {
    let w0 = (1.0 - ta) * (1.0 - tb);
    let w1 = ta * (1.0 - tb);
    let w2 = ta * tb;
    let w3 = (1.0 - ta) * tb;
    Point3::new(
        w0 * corners[0].x + w1 * corners[1].x + w2 * corners[2].x + w3 * corners[3].x,
        w0 * corners[0].y + w1 * corners[1].y + w2 * corners[2].y + w3 * corners[3].y,
        w0 * corners[0].z + w1 * corners[1].z + w2 * corners[2].z + w3 * corners[3].z,
    )
}

fn alloc_dof(next_dof: &mut usize) -> Result<usize> {
    let id = *next_dof;
    *next_dof = next_dof
        .checked_add(1)
        .ok_or_else(|| error("DoF count overflow"))?;
    Ok(id)
}

fn jacobian_cofactors_and_det(map: &TrilinearHex, ref_pt: Point3) -> Result<([[f64; 3]; 3], f64)> {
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
    Ok(([cof0, cof1, cof2], det))
}

fn physical_gradient(cof: &[[f64; 3]; 3], det: f64, g: [f64; 3]) -> [f64; 3] {
    [
        (g[0] * cof[0][0] + g[1] * cof[1][0] + g[2] * cof[2][0]) / det,
        (g[0] * cof[0][1] + g[1] * cof[1][1] + g[2] * cof[2][1]) / det,
        (g[0] * cof[0][2] + g[1] * cof[1][2] + g[2] * cof[2][2]) / det,
    ]
}

/// Recorded `p`-interface constraint between a lower-degree master edge and a
/// higher-degree slave edge.
#[derive(Debug, Clone)]
struct HpEdgeConstraint {
    slave_dofs: Vec<usize>,
    slave_degree: usize,
    edge_key: (VertexId, VertexId),
    master_degree: usize,
}

/// Recorded `p`-interface constraint between a lower-degree master face and a
/// higher-degree slave face's interior DoFs.
#[derive(Debug, Clone)]
struct HpFaceConstraint {
    /// `(slave_dof, ra, rb)` where `(ra, rb) in (0, 1)^2` are coordinates in
    /// `master_cyclic`'s unit square frame.
    slave_nodes: Vec<(usize, f64, f64)>,
    master_face_key: [VertexId; 4],
    master_cyclic: [VertexId; 4],
    master_degree: usize,
}

/// Variable-degree `hp` DoF handler for scalar `Q_p` on a conforming `HexMesh`.
#[derive(Debug, Clone)]
pub struct HpHexDofHandler {
    cell_degrees: Vec<usize>,
    elements: BTreeMap<usize, FeQ3d>,
    bases: BTreeMap<usize, Lagrange1d>,
    edge_min_degree: BTreeMap<(VertexId, VertexId), usize>,
    master_edge_interior: BTreeMap<(VertexId, VertexId), Vec<usize>>,
    master_face_interior: BTreeMap<[VertexId; 4], Vec<usize>>,
    dof_count: usize,
    cell_dofs: Vec<Vec<usize>>,
    boundary_dofs: Vec<usize>,
    dof_points: Vec<Point3>,
    edge_constraints: Vec<HpEdgeConstraint>,
    face_constraints: Vec<HpFaceConstraint>,
}

impl HpHexDofHandler {
    /// Construct a variable-order `hp` DoF numbering on `mesh`, where
    /// `cell_degrees[c]` is the polynomial degree `p_c >= 1` assigned to cell `c`.
    pub fn new(mesh: &HexMesh, cell_degrees: Vec<usize>) -> Result<Self> {
        if cell_degrees.len() != mesh.cells().len() {
            return Err(error("cell_degrees length must match mesh cell count"));
        }
        if cell_degrees.iter().any(|&p| p == 0) {
            return Err(error("all hp cell degrees must be at least 1"));
        }

        let mut elements: BTreeMap<usize, FeQ3d> = BTreeMap::new();
        let mut bases: BTreeMap<usize, Lagrange1d> = BTreeMap::new();
        for &p in &cell_degrees {
            let m = p
                .checked_add(1)
                .ok_or_else(|| error("polynomial degree overflow"))?;
            let _ = m
                .checked_mul(m)
                .and_then(|v| v.checked_mul(m))
                .ok_or_else(|| error("local DoF count overflow"))?;
            isize::try_from(p).map_err(|_| error("polynomial degree overflow"))?;
            if !elements.contains_key(&p) {
                elements.insert(p, FeQ3d::new(p)?);
                bases.insert(p, Lagrange1d::gauss_lobatto(p)?);
            }
        }

        // First pass: determine the minimum degree on every canonical edge and
        // every canonical face (recording the first lowest-degree owner's
        // cyclic vertex frame on each face).
        let mut edge_min_degree: BTreeMap<(VertexId, VertexId), usize> = BTreeMap::new();
        let mut face_min_info: BTreeMap<[VertexId; 4], (usize, [VertexId; 4])> = BTreeMap::new();
        for (c_idx, cell) in mesh.cells().iter().enumerate() {
            let p = cell_degrees[c_idx];
            for &[ea, eb] in HEX_EDGE_VERTICES.iter() {
                let key = edge_key(cell[ea], cell[eb]);
                edge_min_degree
                    .entry(key)
                    .and_modify(|min_p| {
                        if p < *min_p {
                            *min_p = p;
                        }
                    })
                    .or_insert(p);
            }
            for local_face in HEX_FACE_VERTICES.iter() {
                let cyclic = [
                    cell[local_face[0]],
                    cell[local_face[1]],
                    cell[local_face[2]],
                    cell[local_face[3]],
                ];
                let fkey = hex_face_key(cyclic);
                face_min_info
                    .entry(fkey)
                    .and_modify(|(min_p, ref_cyclic)| {
                        if p < *min_p {
                            *min_p = p;
                            *ref_cyclic = cyclic;
                        }
                    })
                    .or_insert((p, cyclic));
            }
        }

        // Derive all boundary edges and faces from `mesh.boundary_faces()`,
        // because in 3D an edge lying on a boundary face can still be shared
        // by multiple cells and thus absent from `mesh.boundary_edges()`.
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

        let mut next_dof = mesh.vertices().len();
        let mut dof_points = mesh.vertices().to_vec();

        // Pre-allocate master interior DoFs for edges with `min_p > 1` in
        // canonical `(lo -> hi)` order.
        let mut master_edge_interior: BTreeMap<(VertexId, VertexId), Vec<usize>> = BTreeMap::new();
        for (&key, &min_p) in &edge_min_degree {
            if min_p <= 1 {
                continue;
            }
            let basis = &bases[&min_p];
            let pa = mesh.vertices()[key.0 .0];
            let pb = mesh.vertices()[key.1 .0];
            let mut ids = Vec::with_capacity(min_p - 1);
            for k in 1..min_p {
                let t = basis.nodes()[k];
                let id = alloc_dof(&mut next_dof)?;
                dof_points.push(Point3::new(
                    pa.x + t * (pb.x - pa.x),
                    pa.y + t * (pb.y - pa.y),
                    pa.z + t * (pb.z - pa.z),
                )?);
                if boundary_edge_keys.contains(&key) {
                    boundary_set.insert(id);
                }
                ids.push(id);
            }
            master_edge_interior.insert(key, ids);
        }

        // Pre-allocate master interior DoFs for faces with `min_p > 1` in the
        // first lowest-degree owner's cyclic frame.
        let mut master_face_interior: BTreeMap<[VertexId; 4], Vec<usize>> = BTreeMap::new();
        for (&fkey, &(min_p, ref_cyclic)) in &face_min_info {
            if min_p <= 1 {
                continue;
            }
            let basis = &bases[&min_p];
            let fc_pts = ref_cyclic.map(|v| mesh.vertices()[v.0]);
            let face_int = min_p - 1;
            let mut ids = Vec::with_capacity(face_int * face_int);
            for b in 1..min_p {
                let tb = basis.nodes()[b];
                for a in 1..min_p {
                    let ta = basis.nodes()[a];
                    let id = alloc_dof(&mut next_dof)?;
                    dof_points.push(bilinear_quad_3d(&fc_pts, ta, tb)?);
                    if boundary_face_keys.contains(&fkey) {
                        boundary_set.insert(id);
                    }
                    ids.push(id);
                }
            }
            master_face_interior.insert(fkey, ids);
        }

        // Second pass: populate cell DoFs and allocate slave DoFs wherever
        // a cell's degree exceeds the incident edge or face minimum degree.
        let mut cell_dofs = Vec::with_capacity(mesh.cells().len());
        let mut edge_constraints = Vec::new();
        let mut face_constraints = Vec::new();
        let ref_unit_corners: [(f64, f64); 4] = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];

        for (c_idx, cell) in mesh.cells().iter().enumerate() {
            let p = cell_degrees[c_idx];
            let m = p + 1;
            let basis = &bases[&p];
            let pts = cell.map(|v| mesh.vertices()[v.0]);
            let map = TrilinearHex::new(pts)?;
            let mut local = vec![0usize; m * m * m];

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

            for (c_local, &(ix, iy, iz)) in corner_coords.iter().enumerate() {
                local[lex(ix, iy, iz)] = cell[c_local].0;
            }

            if p > 1 {
                // 12 edges
                for &[ea, eb] in HEX_EDGE_VERTICES.iter() {
                    let va = cell[ea];
                    let vb = cell[eb];
                    let key = edge_key(va, vb);
                    let min_p = edge_min_degree[&key];
                    let forward = va < vb;

                    let mut slave_ids_storage = Vec::new();
                    let assigned: &[usize] = if p == min_p {
                        &master_edge_interior[&key]
                    } else {
                        let pa = mesh.vertices()[key.0 .0];
                        let pb = mesh.vertices()[key.1 .0];
                        slave_ids_storage.reserve(p - 1);
                        for k in 1..p {
                            let t = basis.nodes()[k];
                            let id = alloc_dof(&mut next_dof)?;
                            dof_points.push(Point3::new(
                                pa.x + t * (pb.x - pa.x),
                                pa.y + t * (pb.y - pa.y),
                                pa.z + t * (pb.z - pa.z),
                            )?);
                            slave_ids_storage.push(id);
                        }
                        edge_constraints.push(HpEdgeConstraint {
                            slave_dofs: slave_ids_storage.clone(),
                            slave_degree: p,
                            edge_key: key,
                            master_degree: min_p,
                        });
                        &slave_ids_storage
                    };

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
                    let (min_p, ref_cyclic) = face_min_info[&fkey];

                    let mut perm = [0usize; 4];
                    for (slot, &v) in cyclic.iter().enumerate() {
                        perm[slot] = ref_cyclic
                            .iter()
                            .position(|&rv| rv == v)
                            .ok_or_else(|| error("inconsistent hex face vertices"))?;
                    }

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

                    if p == min_p {
                        let assigned = &master_face_interior[&fkey];
                        let face_int = p - 1;
                        let q0 = ref_square_corners[perm[0]];
                        let q1 = ref_square_corners[perm[1]];
                        let q3 = ref_square_corners[perm[3]];
                        let da_r = ((q1.0 - q0.0) / p as isize, (q1.1 - q0.1) / p as isize);
                        let db_r = ((q3.0 - q0.0) / p as isize, (q3.1 - q0.1) / p as isize);

                        for b in 1..p {
                            for a in 1..p {
                                let ra =
                                    (q0.0 + a as isize * da_r.0 + b as isize * db_r.0) as usize;
                                let rb =
                                    (q0.1 + a as isize * da_r.1 + b as isize * db_r.1) as usize;
                                let ix = (c0.0 as isize + a as isize * da_c.0 + b as isize * db_c.0)
                                    as usize;
                                let iy = (c0.1 as isize + a as isize * da_c.1 + b as isize * db_c.1)
                                    as usize;
                                let iz = (c0.2 as isize + a as isize * da_c.2 + b as isize * db_c.2)
                                    as usize;
                                local[lex(ix, iy, iz)] = assigned[(rb - 1) * face_int + (ra - 1)];
                            }
                        }
                    } else {
                        let fc_pts = cyclic.map(|v| mesh.vertices()[v.0]);
                        let q0 = ref_unit_corners[perm[0]];
                        let q1 = ref_unit_corners[perm[1]];
                        let q3 = ref_unit_corners[perm[3]];
                        let da_r = (q1.0 - q0.0, q1.1 - q0.1);
                        let db_r = (q3.0 - q0.0, q3.1 - q0.1);

                        let face_int = p - 1;
                        let mut slave_nodes = Vec::with_capacity(face_int * face_int);
                        for b in 1..p {
                            let tb = basis.nodes()[b];
                            for a in 1..p {
                                let ta = basis.nodes()[a];
                                let id = alloc_dof(&mut next_dof)?;
                                dof_points.push(bilinear_quad_3d(&fc_pts, ta, tb)?);
                                let ix = (c0.0 as isize + a as isize * da_c.0 + b as isize * db_c.0)
                                    as usize;
                                let iy = (c0.1 as isize + a as isize * da_c.1 + b as isize * db_c.1)
                                    as usize;
                                let iz = (c0.2 as isize + a as isize * da_c.2 + b as isize * db_c.2)
                                    as usize;
                                local[lex(ix, iy, iz)] = id;

                                let ra = q0.0 + ta * da_r.0 + tb * db_r.0;
                                let rb = q0.1 + ta * da_r.1 + tb * db_r.1;
                                slave_nodes.push((id, ra, rb));
                            }
                        }
                        face_constraints.push(HpFaceConstraint {
                            slave_nodes,
                            master_face_key: fkey,
                            master_cyclic: ref_cyclic,
                            master_degree: min_p,
                        });
                    }
                }

                // Cell interior DoFs
                for iz in 1..p {
                    for iy in 1..p {
                        for ix in 1..p {
                            let id = alloc_dof(&mut next_dof)?;
                            let ref_pt = Point3::new(
                                basis.nodes()[ix],
                                basis.nodes()[iy],
                                basis.nodes()[iz],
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
            cell_degrees,
            elements,
            bases,
            edge_min_degree,
            master_edge_interior,
            master_face_interior,
            dof_count: next_dof,
            cell_dofs,
            boundary_dofs: boundary_set.into_iter().collect(),
            dof_points,
            edge_constraints,
            face_constraints,
        })
    }

    pub fn cell_degree(&self, cell: usize) -> Result<usize> {
        self.cell_degrees
            .get(cell)
            .copied()
            .ok_or_else(|| error("cell index out of range"))
    }

    pub fn fe_for_degree(&self, degree: usize) -> Result<&FeQ3d> {
        self.elements
            .get(&degree)
            .ok_or_else(|| error("degree not present in HpHexDofHandler"))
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

    /// Number of constrained `hp` interface slave DoFs (edge and face slaves).
    pub fn hp_slave_count(&self) -> usize {
        let edge_slaves: usize = self
            .edge_constraints
            .iter()
            .map(|c| c.slave_dofs.len())
            .sum();
        let face_slaves: usize = self
            .face_constraints
            .iter()
            .map(|c| c.slave_nodes.len())
            .sum();
        edge_slaves + face_slaves
    }

    fn master_edge_dofs_for(&self, key: (VertexId, VertexId)) -> Vec<usize> {
        let mut dofs = Vec::new();
        dofs.push(key.0 .0);
        if let Some(m_int) = self.master_edge_interior.get(&key) {
            dofs.extend_from_slice(m_int);
        }
        dofs.push(key.1 .0);
        dofs
    }

    /// Express the `k`-th interior node (`1 <= k < face_deg`) along edge
    /// `(start -> end)` in terms of that edge's master DoFs.
    fn face_edge_node_terms(
        &self,
        start: VertexId,
        end: VertexId,
        k: usize,
        face_deg: usize,
        t_face: f64,
    ) -> Result<Vec<(usize, f64)>> {
        let key = edge_key(start, end);
        let e_deg = self.edge_min_degree[&key];
        let forward = start < end;
        if e_deg == face_deg {
            let idx = if forward { k - 1 } else { face_deg - 1 - k };
            let dof = self.master_edge_interior[&key][idx];
            return Ok(vec![(dof, 1.0)]);
        }
        let t_canon = if forward { t_face } else { 1.0 - t_face };
        let e_basis = self
            .bases
            .get(&e_deg)
            .ok_or_else(|| error("missing edge basis in HpHexDofHandler"))?;
        let master_edge = self.master_edge_dofs_for(key);
        let weights = e_basis.values(t_canon);
        Ok(master_edge
            .into_iter()
            .zip(weights.into_iter())
            .filter(|&(_, w)| w.abs() > 1e-15)
            .collect())
    }

    /// Build the `AffineConstraints` enforcing exact `C^0` continuity across
    /// every variable-degree `p`-interface edge and face.
    ///
    /// Callers may add Dirichlet rules on `self.boundary_dofs()` into the
    /// returned builder before calling `close()`.
    pub fn hp_constraints(&self) -> Result<AffineConstraints> {
        let mut builder = AffineConstraints::new(self.dof_count);

        for c in &self.edge_constraints {
            let slave_basis = &self.bases[&c.slave_degree];
            let master_basis = &self.bases[&c.master_degree];
            let master_edge = self.master_edge_dofs_for(c.edge_key);
            for (slot, &slave_dof) in c.slave_dofs.iter().enumerate() {
                let t = slave_basis.nodes()[slot + 1];
                let weights = master_basis.values(t);
                let terms: Vec<(usize, f64)> = master_edge
                    .iter()
                    .copied()
                    .zip(weights.into_iter())
                    .filter(|&(_, w)| w.abs() > 1e-15)
                    .collect();
                builder.add(slave_dof, 0.0, &terms)?;
            }
        }

        for fc in &self.face_constraints {
            let min_p = fc.master_degree;
            let m = min_p + 1;
            let master_basis = &self.bases[&min_p];
            let [rv0, rv1, rv2, rv3] = fc.master_cyclic;
            let master_face_int = self.master_face_interior.get(&fc.master_face_key);

            // Map each (i, j) node in the (min_p + 1)^2 master face grid onto
            // its master DoF (or edge-interpolated master edge DoFs if an
            // incident cell lowered that edge's minimum degree below min_p).
            let mut grid: Vec<Vec<(usize, f64)>> = Vec::with_capacity(m * m);
            for j in 0..=min_p {
                for i in 0..=min_p {
                    let node_terms = if i == 0 && j == 0 {
                        vec![(rv0.0, 1.0)]
                    } else if i == min_p && j == 0 {
                        vec![(rv1.0, 1.0)]
                    } else if i == min_p && j == min_p {
                        vec![(rv2.0, 1.0)]
                    } else if i == 0 && j == min_p {
                        vec![(rv3.0, 1.0)]
                    } else if j == 0 {
                        self.face_edge_node_terms(rv0, rv1, i, min_p, master_basis.nodes()[i])?
                    } else if i == min_p {
                        self.face_edge_node_terms(rv1, rv2, j, min_p, master_basis.nodes()[j])?
                    } else if j == min_p {
                        self.face_edge_node_terms(rv3, rv2, i, min_p, master_basis.nodes()[i])?
                    } else if i == 0 {
                        self.face_edge_node_terms(rv0, rv3, j, min_p, master_basis.nodes()[j])?
                    } else {
                        let face_ids = master_face_int
                            .ok_or_else(|| error("missing master interior face DoFs"))?;
                        let fid = face_ids[(j - 1) * (min_p - 1) + (i - 1)];
                        vec![(fid, 1.0)]
                    };
                    grid.push(node_terms);
                }
            }

            for &(slave_dof, ra, rb) in &fc.slave_nodes {
                let wa = master_basis.values(ra);
                let wb = master_basis.values(rb);
                let mut acc: BTreeMap<usize, f64> = BTreeMap::new();
                for j in 0..=min_p {
                    for i in 0..=min_p {
                        let w = wa[i] * wb[j];
                        if w.abs() <= 1e-15 {
                            continue;
                        }
                        for &(dof, ew) in &grid[j * m + i] {
                            let entry = acc.entry(dof).or_insert(0.0);
                            *entry += w * ew;
                        }
                    }
                }
                let terms: Vec<(usize, f64)> =
                    acc.into_iter().filter(|&(_, w)| w.abs() > 1e-15).collect();
                builder.add(slave_dof, 0.0, &terms)?;
            }
        }

        Ok(builder)
    }
}

/// Assemble the scalar Poisson stiffness matrix and load vector for a
/// variable-order `hp` `Q_p` space on `HexMesh`.
pub fn assemble_poisson_hp_hex<F: Fn(Point3) -> f64>(
    mesh: &HexMesh,
    dofs: &HpHexDofHandler,
    source: F,
) -> Result<(CsrMatrix, Vec<f64>)> {
    if mesh.cells().len() != dofs.cell_degrees.len() {
        return Err(error("mesh and HpHexDofHandler cell count mismatch"));
    }
    let mut quad_cache: BTreeMap<usize, Vec<LineQuadraturePoint>> = BTreeMap::new();
    let mut coo = CooBuilder::new(dofs.dof_count(), dofs.dof_count());
    let mut rhs = vec![0.0; dofs.dof_count()];

    for (c_idx, cell) in mesh.cells().iter().enumerate() {
        let p = dofs.cell_degree(c_idx)?;
        let fe = dofs.fe_for_degree(p)?;
        if !quad_cache.contains_key(&p) {
            quad_cache.insert(p, gauss_legendre_1d(p + 1)?);
        }
        let q1d = &quad_cache[&p];
        let nd = fe.dof_count();
        let map = TrilinearHex::new(cell.map(|v| mesh.vertices()[v.0]))?;
        let local_dofs = dofs.cell_dofs(c_idx)?;
        let mut ke = vec![0.0; nd * nd];
        let mut fe_vec = vec![0.0; nd];

        for qz in q1d {
            for qy in q1d {
                for qx in q1d {
                    let ref_pt = Point3::new(qx.point, qy.point, qz.point)?;
                    let phys = map.map(ref_pt)?;
                    let (cof, det) = jacobian_cofactors_and_det(&map, ref_pt)?;
                    let jxw = det * qx.weight * qy.weight * qz.weight;
                    let vals = fe.shape_values(ref_pt);
                    let rgrads = fe.reference_gradients(ref_pt);
                    let mut pgrads = Vec::with_capacity(nd);
                    for &g in &rgrads {
                        pgrads.push(physical_gradient(&cof, det, g));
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
            if !rhs[local_dofs[i]].is_finite() {
                return Err(error("nonfinite assembled right hand side"));
            }
            for col in 0..nd {
                coo.add(local_dofs[i], local_dofs[col], ke[i * nd + col])?;
            }
        }
    }
    Ok((coo.into_csr()?, rhs))
}

/// Compute `(L2, H1_seminorm)` errors for a reconstructed `hp` `Q_p` solution
/// on `HexMesh`.
pub fn hp_hex_errors<F, G>(
    mesh: &HexMesh,
    dofs: &HpHexDofHandler,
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
    if mesh.cells().len() != dofs.cell_degrees.len() {
        return Err(error("mesh and HpHexDofHandler cell count mismatch"));
    }
    if u.iter().any(|v| !v.is_finite()) {
        return Err(error("solution vector must be finite"));
    }

    let mut quad_cache: BTreeMap<usize, Vec<LineQuadraturePoint>> = BTreeMap::new();
    let mut l2_sq = 0.0;
    let mut h1_sq = 0.0;

    for (c_idx, cell) in mesh.cells().iter().enumerate() {
        let p = dofs.cell_degree(c_idx)?;
        let fe = dofs.fe_for_degree(p)?;
        if !quad_cache.contains_key(&p) {
            quad_cache.insert(p, gauss_legendre_1d(p + 2)?);
        }
        let q1d = &quad_cache[&p];
        let nd = fe.dof_count();
        let map = TrilinearHex::new(cell.map(|v| mesh.vertices()[v.0]))?;
        let local_dofs = dofs.cell_dofs(c_idx)?;

        for qz in q1d {
            for qy in q1d {
                for qx in q1d {
                    let ref_pt = Point3::new(qx.point, qy.point, qz.point)?;
                    let phys = map.map(ref_pt)?;
                    let (cof, det) = jacobian_cofactors_and_det(&map, ref_pt)?;
                    let jxw = det * qx.weight * qy.weight * qz.weight;
                    let vals = fe.shape_values(ref_pt);
                    let rgrads = fe.reference_gradients(ref_pt);
                    let mut uh = 0.0;
                    let mut rg = [0.0; 3];
                    for i in 0..nd {
                        let ui = u[local_dofs[i]];
                        uh += ui * vals[i];
                        rg[0] += ui * rgrads[i][0];
                        rg[1] += ui * rgrads[i][1];
                        rg[2] += ui * rgrads[i][2];
                    }
                    let gh = physical_gradient(&cof, det, rg);
                    let ex = exact(phys);
                    let eg = exact_grad(phys);
                    if !ex.is_finite() || eg.iter().any(|v| !v.is_finite()) {
                        return Err(error("exact solution returned nonfinite value"));
                    }
                    let du = uh - ex;
                    let dg = [gh[0] - eg[0], gh[1] - eg[1], gh[2] - eg[2]];
                    l2_sq += du * du * jxw;
                    h1_sq += hex_dot(dg, dg) * jxw;
                }
            }
        }
    }
    if !l2_sq.is_finite() || !h1_sq.is_finite() {
        return Err(error("nonfinite error norm"));
    }
    Ok((l2_sq.sqrt(), h1_sq.sqrt()))
}
