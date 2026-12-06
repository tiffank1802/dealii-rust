//! Higher-order orientation of shared entity DoFs.
//!
//! An entity that carries more than one DoF permutes its within-entity indices
//! when two cells traverse it with different orientations. [`EntityDoFPermutation`]
//! models the DoFs as a tensor product of Legendre-type moments over the entity
//! axes (axis 0 fastest) and reports the signed permutation into the canonical
//! ascending-vertex frame.
//!
//! The tests below
//!
//! - check the signed permutation of every entity over all 24 rotations of the
//!   reference cube: the induced set of permutations is a group (the face point
//!   group `D4` for a quad, `Z2` for a line), inverses cancel, and on the
//!   stabilizer of the entity the map is a group homomorphism;
//! - distribute DoFs for a synthetic element with two moments per edge and a
//!   2 x 2 moment grid per face over two hexahedra sharing a face, and check
//!   that both cells identify the same canonical moment with the same global
//!   DoF, the same support point, and signs whose residual is the lowest-order
//!   Piola factor.

use std::collections::BTreeSet;

use dealii_rust_v2::base::{Point, Tensor1};
use dealii_rust_v2::dofs::{DoFHandler, EntityDoFPermutation, EntityMoments};
use dealii_rust_v2::fe::{DofEntity, DofTopology, FiniteElement, MappingKind};
use dealii_rust_v2::grid::{
    FlatTriangulation, Triangulation, local_edge_axis, local_edge_vertices, local_face_axis_side,
    local_vertex_from_upper, local_vertex_upper,
};
use dealii_rust_v2::mapping::MappingQ1;

// ---------------------------------------------------------------------------
// Rotation helpers
// ---------------------------------------------------------------------------

/// All 24 rotations of the reference cube as signed permutation matrices.
fn rotations_3d() -> Vec<[[i32; 3]; 3]> {
    fn permutations(n: usize) -> Vec<Vec<usize>> {
        if n == 0 {
            return vec![Vec::new()];
        }
        let mut out = Vec::new();
        for tail in permutations(n - 1) {
            for position in 0..=tail.len() {
                let mut permutation = tail.clone();
                permutation.insert(position, n - 1);
                out.push(permutation);
            }
        }
        out
    }

    let mut out = Vec::new();
    for permutation in permutations(3) {
        for signs in 0..(1usize << 3) {
            let mut matrix = [[0i32; 3]; 3];
            let mut odd = false;
            for (i, &axis) in permutation.iter().enumerate() {
                for &later in &permutation[i + 1..] {
                    if axis > later {
                        odd = !odd;
                    }
                }
                if (signs >> i) & 1 == 1 {
                    matrix[i][axis] = -1;
                    odd = !odd;
                } else {
                    matrix[i][axis] = 1;
                }
            }
            if !odd {
                out.push(matrix);
            }
        }
    }
    out
}

/// Matrix product of two rotations.
fn matmul_3d(a: &[[i32; 3]; 3], b: &[[i32; 3]; 3]) -> [[i32; 3]; 3] {
    let mut out = [[0i32; 3]; 3];
    for (row, slot) in out.iter_mut().enumerate() {
        for (column, value) in slot.iter_mut().enumerate() {
            *value = (0..3).map(|k| a[row][k] * b[k][column]).sum();
        }
    }
    out
}

/// Apply rotation `r` to a corner of the unit cube, keeping it in `[0, 1]^3`.
fn rotate_point(r: &[[i32; 3]; 3], p: [i32; 3]) -> [i32; 3] {
    let mut q = [0i32; 3];
    for (row, slot) in q.iter_mut().enumerate() {
        let value: i32 = (0..3).map(|k| r[row][k] * p[k]).sum();
        let shift: i32 = r[row].iter().map(|&v| v.min(0)).sum();
        *slot = value - shift;
    }
    q
}

/// Canonical local vertex ids of the unit cube listed after rotation `r`.
///
/// Global vertex ids equal the lexicographic corner index, so the identity
/// rotation gives the canonical order itself.
fn rotated_cube(r: &[[i32; 3]; 3]) -> Vec<usize> {
    (0..8)
        .map(|local| {
            let upper = local_vertex_upper::<3>(local);
            let p = [upper[0] as i32, upper[1] as i32, upper[2] as i32];
            let q = rotate_point(r, p);
            (q[0] + 2 * q[1] + 4 * q[2]) as usize
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Entity helpers
// ---------------------------------------------------------------------------

/// Global vertex ids of `entity` in the local tensor order of the cell.
///
/// Edges use `[lower, upper]` along their free axis; faces use position bit `k`
/// for the `k`-th tangential axis in ascending axis order.
fn entity_tensor_vertices<const DIM: usize>(
    cell_vertices: &[usize],
    entity: DofEntity,
) -> Vec<usize> {
    match entity {
        DofEntity::Edge(edge, _) => {
            let [lower, upper] = local_edge_vertices::<DIM>(edge);
            vec![cell_vertices[lower], cell_vertices[upper]]
        }
        DofEntity::Face(face, _) => {
            let (axis, side) = local_face_axis_side::<DIM>(face);
            (0..(1usize << (DIM - 1)))
                .map(|position| {
                    let mut upper = [false; DIM];
                    upper[axis] = side == 1;
                    let mut bit = 0;
                    for (d, flag) in upper.iter_mut().enumerate() {
                        if d == axis {
                            continue;
                        }
                        *flag = (position >> bit) & 1 == 1;
                        bit += 1;
                    }
                    cell_vertices[local_vertex_from_upper::<DIM>(upper)]
                })
                .collect()
        }
        DofEntity::Vertex(_) | DofEntity::Cell(_) => {
            panic!("only edge and face entities have a tensor order")
        }
    }
}

/// Local face of `cell` whose global vertex set is `target`.
fn find_face(cell: &[usize], target: &BTreeSet<usize>) -> usize {
    (0..6)
        .find(|&face| {
            entity_tensor_vertices::<3>(cell, DofEntity::Face(face, 0))
                .into_iter()
                .collect::<BTreeSet<_>>()
                == *target
        })
        .expect("the rotated cube still contains the physical face")
}

/// Signed moment permutation of the physical face `target` for rotation `r`.
fn face_permutation(
    r: &[[i32; 3]; 3],
    target: &BTreeSet<usize>,
    moments: &[usize],
) -> EntityDoFPermutation {
    let cell = rotated_cube(r);
    let face = find_face(&cell, target);
    let vertices = entity_tensor_vertices::<3>(&cell, DofEntity::Face(face, 0));
    EntityDoFPermutation::from_vertices(&vertices, moments).unwrap()
}

/// Signed moment permutation of the physical edge `target` for rotation `r`.
fn edge_permutation(
    r: &[[i32; 3]; 3],
    target: &BTreeSet<usize>,
    moments: &[usize],
) -> EntityDoFPermutation {
    let cell = rotated_cube(r);
    let edge = (0..12)
        .find(|&edge| {
            let [lower, upper] = local_edge_vertices::<3>(edge);
            [cell[lower], cell[upper]]
                .into_iter()
                .collect::<BTreeSet<_>>()
                == *target
        })
        .expect("the rotated cube still contains the physical edge");
    let vertices = entity_tensor_vertices::<3>(&cell, DofEntity::Edge(edge, 0));
    EntityDoFPermutation::from_vertices(&vertices, moments).unwrap()
}

// ---------------------------------------------------------------------------
// Group action
// ---------------------------------------------------------------------------

#[test]
fn face_moment_permutations_over_all_rotations_form_a_group() {
    let moments = [2usize, 2];
    let physical: BTreeSet<usize> = [0, 1, 2, 3].into();
    let rotations = rotations_3d();
    assert_eq!(rotations.len(), 24);

    let mut image: Vec<EntityDoFPermutation> = Vec::new();
    for rotation in &rotations {
        let permutation = face_permutation(rotation, &physical, &moments);
        assert_eq!(permutation.len(), 4);
        // Inverse orientation cancels the permutation.
        assert!(
            permutation
                .compose(&permutation.inverse())
                .unwrap()
                .is_identity()
        );
        if !image.contains(&permutation) {
            image.push(permutation);
        }
    }

    // The 24 rotations induce the full 8-element point group of the quad.
    assert_eq!(image.len(), 8);
    assert!(image.contains(&EntityDoFPermutation::identity(4)));

    // Closure and inverses: the rotations act through this group.
    for a in &image {
        for b in &image {
            let product = a.compose(b).unwrap();
            assert!(
                image.contains(&product),
                "{a:?} after {b:?} leaves the group"
            );
            assert!(image.contains(&product.inverse()));
        }
    }

    // On the stabilizer of the face (rotations about its normal) the map is a
    // group homomorphism: P(r1) after P(r2) equals P(r1 * r2).
    let stabilizer: Vec<[[i32; 3]; 3]> = rotations
        .iter()
        .copied()
        .filter(|r| {
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]
                .iter()
                .all(|&p| rotate_point(r, p)[2] == 0)
        })
        .collect();
    assert_eq!(stabilizer.len(), 4);
    for r1 in &stabilizer {
        for r2 in &stabilizer {
            let composed = face_permutation(r1, &physical, &moments)
                .compose(&face_permutation(r2, &physical, &moments))
                .unwrap();
            let product = face_permutation(&matmul_3d(r1, r2), &physical, &moments);
            assert_eq!(composed, product, "homomorphism on the stabilizer");
        }
    }
}

#[test]
fn edge_moment_permutations_over_all_rotations_form_a_group() {
    let moments = [2usize];
    let physical: BTreeSet<usize> = [0, 1].into();
    let rotations = rotations_3d();

    let mut image: Vec<EntityDoFPermutation> = Vec::new();
    for rotation in &rotations {
        let permutation = edge_permutation(rotation, &physical, &moments);
        assert_eq!(permutation.len(), 2);
        assert!(
            permutation
                .compose(&permutation.inverse())
                .unwrap()
                .is_identity()
        );
        if !image.contains(&permutation) {
            image.push(permutation);
        }
    }

    // A line has the two-element group {identity, reversal}.
    assert_eq!(image.len(), 2);
    assert!(image.contains(&EntityDoFPermutation::identity(2)));
    let reversal = image
        .iter()
        .find(|permutation| !permutation.is_identity())
        .unwrap()
        .clone();
    assert_eq!(
        reversal.compose(&reversal).unwrap(),
        EntityDoFPermutation::identity(2)
    );
    assert_eq!(reversal.determinant(), -1);
}

// ---------------------------------------------------------------------------
// Synthetic finite element and global identification
// ---------------------------------------------------------------------------

/// Independent geometric oracle for the signed moment permutation.
///
/// The canonical frame is built from the smallest vertex id and the neighbours
/// ordered by id; each local tensor axis is aligned with a canonical axis by
/// comparing the *physical coordinate* directions of the entity corners (a
/// local axis is reversed when it points opposite to its canonical axis). This
/// mirrors the definition of the frame without using the bit arithmetic of the
/// implementation under test.
fn oracle_permutation(
    points: &[[f64; 3]],
    local_vertices: &[usize],
    moments: &[usize],
) -> Vec<(usize, i8)> {
    let d = moments.len();
    let corner = |position: usize| points[local_vertices[position]];
    let origin = (0..local_vertices.len())
        .min_by_key(|&position| local_vertices[position])
        .expect("entity has vertices");
    let mut neighbours: Vec<usize> = (0..d).map(|axis| origin ^ (1 << axis)).collect();
    neighbours.sort_by_key(|&position| local_vertices[position]);

    let subtract = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| a[k] * b[k]).sum::<f64>();
    let mut axis_map = vec![0usize; d];
    let mut reversed = vec![false; d];
    for axis in 0..d {
        // Positive direction of local axis `axis`: from bit 0 to bit 1. The
        // origin may sit at bit 1, in which case the origin-to-neighbour
        // direction points backwards along the axis.
        let mut local = subtract(corner(origin ^ (1 << axis)), corner(origin));
        if (origin >> axis) & 1 == 1 {
            local = [-local[0], -local[1], -local[2]];
        }
        let canonical = neighbours
            .iter()
            .position(|&position| {
                dot(local, subtract(corner(position), corner(origin))).abs() > 0.5
            })
            .expect("every local axis is a canonical axis");
        axis_map[axis] = canonical;
        reversed[axis] = dot(
            local,
            subtract(corner(neighbours[canonical]), corner(origin)),
        ) < 0.0;
    }

    let mut canonical_moments = vec![0usize; d];
    for (axis, &canonical) in axis_map.iter().enumerate() {
        canonical_moments[canonical] = moments[axis];
    }
    let strides = |counts: &[usize]| {
        let mut strides = vec![1usize; d];
        for axis in 1..d {
            strides[axis] = strides[axis - 1] * counts[axis - 1];
        }
        strides
    };
    let local_stride = strides(moments);
    let canonical_stride = strides(&canonical_moments);
    let total: usize = moments.iter().product();
    (0..total)
        .map(|local| {
            let mut canonical = 0usize;
            let mut coefficient = 1i8;
            for axis in 0..d {
                let moment = (local / local_stride[axis]) % moments[axis];
                canonical += moment * canonical_stride[axis_map[axis]];
                if reversed[axis] && moment % 2 == 1 {
                    coefficient = -coefficient;
                }
            }
            (canonical, coefficient)
        })
        .collect()
}

/// Vertex coordinates of the `3 x 2 x 2` lattice, `id = i + 3j + 6k`.
fn lattice_points() -> Vec<[f64; 3]> {
    (0..12)
        .map(|id| {
            let i = id % 3;
            let j = (id / 3) % 2;
            let k = id / 6;
            [i as f64, j as f64, k as f64]
        })
        .collect()
}

/// Synthetic tensor-product moment element: two moments per edge (covariant)
/// and a `2^(DIM-1)` moment grid per face (contravariant).
///
/// Within-entity index `i` encodes the multi-index with axis 0 fastest, the
/// ordering assumed by [`EntityDoFPermutation`]. Support points are tensor
/// Gauss points of the 2-point rule.
struct SyntheticMomentFe<const DIM: usize> {
    support_points: Vec<Point<DIM>>,
    entities: Vec<DofEntity>,
    components: Vec<usize>,
    mappings: Vec<MappingKind>,
}

impl<const DIM: usize> SyntheticMomentFe<DIM> {
    fn new() -> Self {
        assert!(DIM >= 2, "the synthetic element needs edges and faces");
        let gauss = [0.5 - 0.5 / 3.0_f64.sqrt(), 0.5 + 0.5 / 3.0_f64.sqrt()];
        let corner = |local: usize| {
            let upper = local_vertex_upper::<DIM>(local);
            let mut coords = [0.0_f64; DIM];
            for (slot, &is_upper) in coords.iter_mut().zip(upper.iter()) {
                *slot = if is_upper { 1.0 } else { 0.0 };
            }
            coords
        };

        let mut support_points = Vec::new();
        let mut entities = Vec::new();
        let mut components = Vec::new();
        let mut mappings = Vec::new();

        for edge in 0..DIM * (1usize << (DIM - 1)) {
            let [lower, upper] = local_edge_vertices::<DIM>(edge);
            let axis = local_edge_axis::<DIM>(edge);
            let a = corner(lower);
            let b = corner(upper);
            for (moment, &t) in gauss.iter().enumerate() {
                let mut coords = [0.0_f64; DIM];
                for d in 0..DIM {
                    coords[d] = (1.0 - t) * a[d] + t * b[d];
                }
                support_points.push(Point(coords));
                entities.push(DofEntity::Edge(edge, moment));
                components.push(axis);
                mappings.push(MappingKind::PiolaCovariant);
            }
        }

        for face in 0..2 * DIM {
            let (axis, side) = local_face_axis_side::<DIM>(face);
            let tangential: Vec<usize> = (0..DIM).filter(|&d| d != axis).collect();
            for moment in 0..(1usize << (DIM - 1)) {
                let mut coords = [0.5_f64; DIM];
                coords[axis] = side as f64;
                for (bit, &d) in tangential.iter().enumerate() {
                    coords[d] = gauss[(moment >> bit) & 1];
                }
                support_points.push(Point(coords));
                entities.push(DofEntity::Face(face, moment));
                components.push(axis);
                mappings.push(MappingKind::PiolaContravariant);
            }
        }

        Self {
            support_points,
            entities,
            components,
            mappings,
        }
    }
}

impl<const DIM: usize> FiniteElement<DIM> for SyntheticMomentFe<DIM> {
    fn topology(&self) -> DofTopology {
        DofTopology {
            per_vertex: 0,
            per_edge: 2,
            per_face: if DIM >= 3 { 1usize << (DIM - 1) } else { 0 },
            per_cell: 0,
        }
    }

    fn n_dofs_per_cell(&self) -> usize {
        self.support_points.len()
    }

    fn n_components(&self) -> usize {
        DIM
    }

    fn mapping_kind(&self) -> MappingKind {
        MappingKind::PiolaContravariant
    }

    fn component_of_dof(&self, i: usize) -> usize {
        self.components[i]
    }

    fn support_points(&self) -> &[Point<DIM>] {
        &self.support_points
    }

    fn is_continuous(&self) -> bool {
        true
    }

    fn dof_entity(&self, i: usize) -> DofEntity {
        self.entities[i]
    }

    fn dof_mapping_kind(&self, i: usize) -> MappingKind {
        self.mappings[i]
    }

    fn shape_value(&self, _i: usize, _comp: usize, _xi: Point<DIM>) -> f64 {
        0.0
    }

    fn shape_grad(&self, _i: usize, _comp: usize, _xi: Point<DIM>) -> Tensor1<DIM> {
        Tensor1::zero()
    }
}

/// Two unit hexahedra sharing the face `x = 1`.
///
/// Vertex id `(i, j, k) = i + 3j + 6k` on a `3 x 2 x 2` lattice. The left cube
/// is listed naturally; the right cube `[1, 2] x [0, 1]^2` is listed after a
/// 90 degree rotation about the y axis, which keeps a positive Jacobian
/// determinant but permutes the local frame of the shared entities.
fn two_hexes_rotated() -> FlatTriangulation<3, 3> {
    let vertices: Vec<Point<3>> = lattice_points().into_iter().map(Point).collect();

    // Storage order: bit `d` selects the upper end of axis `d`.
    let left: Vec<usize> = (0..8)
        .map(|storage| {
            let x = storage & 1;
            let y = (storage >> 1) & 1;
            let z = (storage >> 2) & 1;
            x + 3 * y + 6 * z
        })
        .collect();
    let rotation = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]];
    let right: Vec<usize> = (0..8)
        .map(|storage| {
            let p = [
                (storage & 1) as i32,
                ((storage >> 1) & 1) as i32,
                ((storage >> 2) & 1) as i32,
            ];
            let q = rotate_point(&rotation, p);
            (1 + q[0]) as usize + 3 * q[1] as usize + 6 * q[2] as usize
        })
        .collect();

    FlatTriangulation::<3, 3>::new(vertices, vec![left, right]).unwrap()
}

#[test]
fn moment_permutations_match_the_physical_frame_transition() {
    let tria = two_hexes_rotated();
    let points = lattice_points();
    for cell in 0..2 {
        let geometry = tria.cell_geometry(cell).unwrap();
        for face in 0..6 {
            let vertices =
                entity_tensor_vertices::<3>(&geometry.vertex_ids, DofEntity::Face(face, 0));
            let expected = oracle_permutation(&points, &vertices, &[2, 2]);
            let actual = EntityDoFPermutation::from_vertices(&vertices, &[2, 2]).unwrap();
            assert_eq!(
                actual.entries(),
                expected.as_slice(),
                "cell {cell} face {face}"
            );
        }
        for edge in 0..12 {
            let vertices =
                entity_tensor_vertices::<3>(&geometry.vertex_ids, DofEntity::Edge(edge, 0));
            let expected = oracle_permutation(&points, &vertices, &[2]);
            let actual = EntityDoFPermutation::from_vertices(&vertices, &[2]).unwrap();
            assert_eq!(
                actual.entries(),
                expected.as_slice(),
                "cell {cell} edge {edge}"
            );
        }
    }
}

#[test]
fn shared_entity_dofs_are_identified_in_the_canonical_frame() {
    let tria = two_hexes_rotated();
    let points = lattice_points();
    let fe = SyntheticMomentFe::<3>::new();
    let moments = EntityMoments::new(vec![2], vec![2, 2]);
    let dh = DoFHandler::distribute_dofs_with_entity_moments(
        &tria,
        &fe,
        &MappingQ1::<3>::new(),
        &moments,
    )
    .unwrap();

    // 20 unique edges x 2 moments + 11 unique faces x 4 moments.
    assert_eq!(dh.n_dofs(), 84);

    // Entries per shared entity: (cell, canonical, global, sign, coefficient).
    let mut per_entity: std::collections::BTreeMap<Vec<usize>, Vec<(usize, usize, usize, i8, i8)>> =
        std::collections::BTreeMap::new();
    for cell in 0..2 {
        let geometry = tria.cell_geometry(cell).unwrap();
        for local in 0..dh.dofs_per_cell() {
            let entity = fe.dof_entity(local);
            let (index, axes) = match entity {
                DofEntity::Edge(_, index) => (index, moments.edge.as_slice()),
                DofEntity::Face(_, index) => (index, moments.face.as_slice()),
                _ => continue,
            };
            let vertices = entity_tensor_vertices::<3>(&geometry.vertex_ids, entity);
            let mut sorted = vertices.clone();
            sorted.sort_unstable();
            // Independent oracle for the canonical moment and coefficient of
            // this local DoF.
            let (canonical, coefficient) = oracle_permutation(&points, &vertices, axes)[index];
            let (global, sign) = dh.cell_dof(cell, local).unwrap();
            per_entity.entry(sorted).or_default().push((
                cell,
                canonical,
                global,
                sign,
                coefficient,
            ));
        }
    }

    let mut shared_entities = 0;
    for (vertices, entries) in &per_entity {
        let in_both =
            entries.iter().any(|entry| entry.0 == 0) && entries.iter().any(|entry| entry.0 == 1);
        if !in_both {
            continue;
        }
        shared_entities += 1;
        let n_moments = entries.len() / 2;
        let mut residual = None;
        for canonical in 0..n_moments {
            let a = entries
                .iter()
                .find(|entry| entry.0 == 0 && entry.1 == canonical)
                .expect("cell 0 has every canonical moment");
            let b = entries
                .iter()
                .find(|entry| entry.0 == 1 && entry.1 == canonical)
                .expect("cell 1 has every canonical moment");
            assert_eq!(
                a.2, b.2,
                "entity {vertices:?} moment {canonical}: one global DoF"
            );
            // sign = lowest-order Piola factor * moment coefficient. The
            // lowest-order factor is constant per entity, so the residual must
            // not depend on the moment.
            let value = a.3 * b.3 * a.4 * b.4;
            match residual {
                None => residual = Some(value),
                Some(previous) => assert_eq!(
                    previous, value,
                    "entity {vertices:?}: lowest-order residual changed at moment {canonical}"
                ),
            }
        }
        // The canonical moment indices are exactly 0..n_moments, once per cell.
        for canonical in 0..n_moments {
            assert_eq!(
                entries.iter().filter(|entry| entry.1 == canonical).count(),
                2,
                "entity {vertices:?} moment {canonical}"
            );
        }
    }
    // Four shared edges plus the shared face.
    assert_eq!(shared_entities, 5);
}

#[test]
fn signed_prolongation_encodes_moment_coefficients() {
    let tria = two_hexes_rotated();
    let fe = SyntheticMomentFe::<3>::new();
    let moments = EntityMoments::new(vec![2], vec![2, 2]);
    let dh = DoFHandler::distribute_dofs_with_entity_moments(
        &tria,
        &fe,
        &MappingQ1::<3>::new(),
        &moments,
    )
    .unwrap();

    let n_dofs = dh.n_dofs();
    let dofs_per_cell = dh.dofs_per_cell();
    let mut constraints = dh.signed_prolongation_constraints().unwrap();
    constraints.close().unwrap();
    assert_eq!(constraints.size(), dh.signed_prolongation_size());

    let mut negative = 0;
    for cell in 0..dh.n_cells() {
        for local in 0..dofs_per_cell {
            let (dof, sign) = dh.cell_dof(cell, local).unwrap();
            let line = constraints
                .get(n_dofs + cell * dofs_per_cell + local)
                .unwrap()
                .unwrap();
            assert_eq!(line.entries(), &[(dof, sign as f64)]);
            assert_eq!(line.inhomogeneity(), 0.0);
            if sign == -1 {
                negative += 1;
            }
        }
    }
    // The rotated neighbour sees several shared entity moments with flipped
    // signs, so the augmented system is not sign-trivial.
    assert!(negative > 0);
    assert_eq!(constraints.free_dofs(), (0..n_dofs).collect::<Vec<usize>>());
}
