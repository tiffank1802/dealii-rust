//! Orientation and conformity of shared edge and face degrees of freedom.
//!
//! The canonical orientation of every entity is defined by ascending global
//! vertex ids: the origin is the smallest vertex id and the tangential axes are
//! ordered by ascending neighbour id. `DoFHandler::cell_dof_signs` reports the
//! signed local-to-global relation `x_local = sign * x_global` for the
//! lowest-order `H(curl)` (Nedelec, edge DoFs) and `H(div)` (Raviart-Thomas,
//! face/edge DoFs) elements.

use dealii_rust_v2::base::{Point, Tensor1};
use dealii_rust_v2::dofs::{AffineConstraints, DoFHandler};
use dealii_rust_v2::fe::{
    DofEntity, DofTopology, FeNedelec, FeQ, FeRaviartThomas, FiniteElement, MappingKind,
};
use dealii_rust_v2::grid::{
    FlatTriangulation, LineMesh, Triangulation, local_vertex_upper, storage_vertex_to_local,
};
use dealii_rust_v2::mapping::{Mapping, MappingQ1};

/// Convert a cell given in canonical local vertex order into the hypercube
/// storage order expected by [`FlatTriangulation::new`].
fn storage_order<const DIM: usize>(canonical: &[usize]) -> Vec<usize> {
    (0..canonical.len())
        .map(|storage| canonical[storage_vertex_to_local::<DIM>(storage)])
        .collect()
}

/// Local DoF of `cell` whose support point equals `target`.
fn local_dof_at<const DIM: usize>(
    dh: &DoFHandler<DIM, DIM>,
    cell: usize,
    target: Point<DIM>,
) -> usize {
    let points = dh.dof_support_points();
    for (local, &dof) in dh.cell_dofs(cell).unwrap().iter().enumerate() {
        let point = points[dof];
        if point
            .0
            .iter()
            .zip(target.0.iter())
            .all(|(a, b)| (a - b).abs() <= 1e-12)
        {
            return local;
        }
    }
    panic!("no local DoF of cell {cell} at {target:?}");
}

/// Number of cells that reference each global DoF.
fn dof_occurrences<const DIM: usize, const SPACEDIM: usize>(
    dh: &DoFHandler<DIM, SPACEDIM>,
) -> Vec<usize> {
    let mut counts = vec![0usize; dh.n_dofs()];
    for cell in 0..dh.n_cells() {
        for &dof in dh.cell_dofs(cell).unwrap() {
            counts[dof] += 1;
        }
    }
    counts
}

/// Assert that distinct global DoFs carry distinct support points.
fn assert_unique_support_points<const DIM: usize, const SPACEDIM: usize>(
    dh: &DoFHandler<DIM, SPACEDIM>,
) {
    let points = dh.dof_support_points();
    for a in 0..points.len() {
        for b in (a + 1)..points.len() {
            let same = points[a]
                .0
                .iter()
                .zip(points[b].0.iter())
                .all(|(x, y)| (x - y).abs() <= 1e-12);
            assert!(!same, "DoFs {a} and {b} share the support point");
        }
    }
}

/// Check that the two cells sharing the entity at `target` see it as one
/// global DoF with signs consistent with the physical Piola direction.
///
/// `is_normal` selects the direction of the local functional: the tangent
/// `J e_axis` of a line integral (`H(curl)`) or the normal `J^{-T} e_axis` of a
/// flux (`H(div)`). The test asserts `sign_a * sign_b` equals the relative
/// direction of the two physical vectors, which is exactly the condition that
/// the global basis function is single-valued on the shared entity.
fn check_shared_entity<const DIM: usize>(
    tria: &FlatTriangulation<DIM, DIM>,
    fe: &dyn FiniteElement<DIM>,
    target: Point<DIM>,
    is_normal: bool,
) {
    let mapping = MappingQ1::<DIM>::new();
    let dh = DoFHandler::distribute_dofs(tria, fe, &mapping).unwrap();
    let local_a = local_dof_at(&dh, 0, target);
    let local_b = local_dof_at(&dh, 1, target);
    let (global_a, sign_a) = dh.cell_dof(0, local_a).unwrap();
    let (global_b, sign_b) = dh.cell_dof(1, local_b).unwrap();
    assert_eq!(global_a, global_b, "shared entity must own one global DoF");

    let axis_of = |local: usize| -> usize {
        let point = fe.support_points()[local];
        (0..DIM)
            .find(|&d| {
                if is_normal {
                    point.0[d].abs() < 1e-12 || (point.0[d] - 1.0).abs() < 1e-12
                } else {
                    point.0[d].abs() > 1e-12 && (point.0[d] - 1.0).abs() > 1e-12
                }
            })
            .expect("support point must have a distinguished coordinate")
    };

    let geom_a = tria.cell_geometry(0).unwrap();
    let geom_b = tria.cell_geometry(1).unwrap();
    let (_, inv_a) = mapping.jacobian_det_and_inv(&geom_a, target).unwrap();
    let (_, inv_b) = mapping.jacobian_det_and_inv(&geom_b, target).unwrap();
    let jac_a = mapping.jacobian(&geom_a, target).unwrap();
    let jac_b = mapping.jacobian(&geom_b, target).unwrap();

    let mut dir_a = [0.0_f64; DIM];
    let mut dir_b = [0.0_f64; DIM];
    let axis_a = axis_of(local_a);
    let axis_b = axis_of(local_b);
    for row in 0..DIM {
        if is_normal {
            // J^{-T} e_axis is row `axis` of J^{-1}.
            dir_a[row] = inv_a.0[axis_a][row];
            dir_b[row] = inv_b.0[axis_b][row];
        } else {
            dir_a[row] = jac_a.0[row][axis_a];
            dir_b[row] = jac_b.0[row][axis_b];
        }
    }
    let dot: f64 = (0..DIM).map(|r| dir_a[r] * dir_b[r]).sum();
    assert!(dot.abs() > 1e-9, "physical directions must be parallel");
    let physical = if dot > 0.0 { 1 } else { -1 };
    assert_eq!(
        (sign_a * sign_b) as i32,
        physical,
        "signs {sign_a}/{sign_b} disagree with physical directions {dir_a:?}/{dir_b:?}"
    );
}

/// Two unit squares sharing the edge `x = 1`.
///
/// The right cell is listed with a rotated vertex order, so its local frame on
/// the shared edge is permuted relative to the left cell. Both cells keep a
/// positive Jacobian determinant.
fn two_quads_rotated() -> FlatTriangulation<2, 2> {
    FlatTriangulation::<2, 2>::new(
        vec![
            Point([0.0, 0.0]),
            Point([1.0, 0.0]),
            Point([0.0, 1.0]),
            Point([1.0, 1.0]),
            Point([2.0, 0.0]),
            Point([2.0, 1.0]),
        ],
        // Storage order: cell 1 is the rotated listing of [1, 2] x [0, 1].
        vec![vec![0, 1, 2, 3], vec![3, 1, 5, 4]],
    )
    .unwrap()
}

#[test]
fn nd0_shared_edge_unifies_with_opposite_signs() {
    let tria = two_quads_rotated();
    let fe = FeNedelec::<2>::new().unwrap();
    let dh = DoFHandler::distribute_dofs(&tria, &fe, &MappingQ1::<2>::new()).unwrap();

    // Four edges per cell minus the shared one.
    assert_eq!(dh.n_dofs(), 7);
    assert_eq!(dh.boundary_dofs().len(), 6);

    let midpoint = Point([1.0, 0.5]);
    let local_left = local_dof_at(&dh, 0, midpoint);
    let local_right = local_dof_at(&dh, 1, midpoint);
    let (global_left, sign_left) = dh.cell_dof(0, local_left).unwrap();
    let (global_right, sign_right) = dh.cell_dof(1, local_right).unwrap();

    // The shared edge is one global DoF seen with opposite local directions.
    assert_eq!(global_left, global_right);
    // The left cell traverses the edge upwards (globals 1 -> 3, ascending).
    assert_eq!(sign_left, 1);
    assert_eq!(sign_right, -1);

    check_shared_entity(&tria, &fe, midpoint, false);
}

#[test]
fn rt0_shared_face_unifies_with_opposite_normals() {
    // 2 x 1 x 1 box of hexahedra with vertex id(i, j, k) = i + 3j + 6k.
    let vertices: Vec<Point<3>> = (0..12)
        .map(|id| {
            let i = id % 3;
            let j = (id / 3) % 2;
            let k = id / 6;
            Point([i as f64, j as f64, k as f64])
        })
        .collect();
    let left = storage_order::<3>(&[0, 1, 3, 4, 6, 7, 9, 10]);
    // Same cube rotated by 180 degrees about the y axis: the shared face is the
    // local x-upper face, whose local normal points opposite to the canonical
    // (ascending global vertex id) normal of the interface.
    let right = storage_order::<3>(&[8, 7, 11, 10, 2, 1, 5, 4]);
    let tria = FlatTriangulation::<3, 3>::new(vertices, vec![left, right]).unwrap();

    let fe = FeRaviartThomas::<3>::new().unwrap();
    let dh = DoFHandler::distribute_dofs(&tria, &fe, &MappingQ1::<3>::new()).unwrap();

    // Six faces per cell minus the shared face.
    assert_eq!(dh.n_dofs(), 11);
    assert_eq!(dh.boundary_dofs().len(), 10);

    let centroid = Point([1.0, 0.5, 0.5]);
    let local_left = local_dof_at(&dh, 0, centroid);
    let local_right = local_dof_at(&dh, 1, centroid);
    let (global_left, sign_left) = dh.cell_dof(0, local_left).unwrap();
    let (global_right, sign_right) = dh.cell_dof(1, local_right).unwrap();

    assert_eq!(global_left, global_right);
    assert_eq!(sign_left, 1);
    assert_eq!(sign_right, -1);

    check_shared_entity(&tria, &fe, centroid, true);
}

/// All signed permutation matrices of the given dimension with determinant
/// `+1`, i.e. the rotations of the reference hypercube.
fn rotations<const DIM: usize>() -> Vec<[[i32; DIM]; DIM]> {
    fn permutations(n: usize) -> Vec<Vec<usize>> {
        if n == 0 {
            return vec![Vec::new()];
        }
        let mut out = Vec::new();
        for tail in permutations(n - 1) {
            for position in 0..=tail.len() {
                let mut p = tail.clone();
                p.insert(position, n - 1);
                out.push(p);
            }
        }
        out
    }

    let mut out = Vec::new();
    for perm in permutations(DIM) {
        for signs in 0..(1usize << DIM) {
            let mut matrix = [[0i32; DIM]; DIM];
            let mut odd = false;
            for (i, &axis) in perm.iter().enumerate() {
                for &later in &perm[i + 1..] {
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

/// Brute-force the sign convention over every rotation of a neighbour cell.
///
/// A conforming pair of cells must give well-defined global DoFs for every
/// orientation of the neighbour, and the sign products must match the physical
/// Piola directions exactly.
#[test]
fn orientation_signs_match_physical_piola_directions() {
    // 2D: two unit squares sharing the edge x = 1.
    let vertices_2d: Vec<Point<2>> = (0..6)
        .map(|id| Point([(id % 3) as f64, (id / 3) as f64]))
        .collect();
    let left_2d = storage_order::<2>(&[0, 1, 3, 4]);
    let nd = FeNedelec::<2>::new().unwrap();
    let rt_2d = FeRaviartThomas::<2>::new().unwrap();
    let edge_midpoint = Point([1.0, 0.5]);
    for r in rotations::<2>() {
        let canonical: Vec<usize> = (0..4)
            .map(|position| {
                let upper = local_vertex_upper::<2>(position);
                // Shift the rotated unit cube back into [1, 2] x [0, 1].
                let shift = |row: [i32; 2]| row.iter().map(|&v| v.min(0)).sum::<i32>();
                let x = 1 - shift(r[0]) + r[0][0] * upper[0] as i32 + r[0][1] * upper[1] as i32;
                let y = -shift(r[1]) + r[1][0] * upper[0] as i32 + r[1][1] * upper[1] as i32;
                (x + 3 * y) as usize
            })
            .collect();
        let tria = FlatTriangulation::<2, 2>::new(
            vertices_2d.clone(),
            vec![left_2d.clone(), storage_order::<2>(&canonical)],
        )
        .unwrap();
        check_shared_entity(&tria, &nd, edge_midpoint, false);
        check_shared_entity(&tria, &rt_2d, edge_midpoint, true);
    }

    // 3D: two unit cubes sharing the face x = 1.
    let vertices_3d: Vec<Point<3>> = (0..12)
        .map(|id| {
            let i = id % 3;
            let j = (id / 3) % 2;
            let k = id / 6;
            Point([i as f64, j as f64, k as f64])
        })
        .collect();
    let left_3d = storage_order::<3>(&[0, 1, 3, 4, 6, 7, 9, 10]);
    let nd_3d = FeNedelec::<3>::new().unwrap();
    let rt_3d = FeRaviartThomas::<3>::new().unwrap();
    let face_centroid = Point([1.0, 0.5, 0.5]);
    let edge_midpoint_3d = Point([1.0, 0.5, 0.0]);
    for r in rotations::<3>() {
        let canonical: Vec<usize> = (0..8)
            .map(|position| {
                let upper = local_vertex_upper::<3>(position);
                let mut physical = [0i32; 3];
                for row in 0..3 {
                    // Shift the rotated unit cube back into [1, 2] x [0, 1]^2.
                    let shift: i32 = r[row].iter().map(|&v| v.min(0)).sum();
                    physical[row] = (row == 0) as i32 - shift
                        + (0..3).map(|k| r[row][k] * upper[k] as i32).sum::<i32>();
                }
                (physical[0] + 3 * physical[1] + 6 * physical[2]) as usize
            })
            .collect();
        let tria = FlatTriangulation::<3, 3>::new(
            vertices_3d.clone(),
            vec![left_3d.clone(), storage_order::<3>(&canonical)],
        )
        .unwrap();
        check_shared_entity(&tria, &nd_3d, edge_midpoint_3d, false);
        check_shared_entity(&tria, &rt_3d, face_centroid, true);
    }
}

#[test]
fn mapping_q1_follows_the_canonical_grid_order() {
    // The mapping consumes CellGeometry vertices in the canonical local order
    // of `grid`: the reference corner of canonical vertex `local` must map to
    // exactly `cell.vertices[local]`. This holds for whichever convention the
    // grid exposes (deal.II's authentic order is lexicographic in the vertices
    // and `-x, +x, -y, +y` in the 2D faces).
    let mesh = FlatTriangulation::<2, 2>::unit_hypercube().unwrap();
    let cell = mesh.cell_geometry(0).unwrap();
    let mapping = MappingQ1::<2>::new();
    for local in 0..4 {
        let upper = local_vertex_upper::<2>(local);
        let xi = Point([
            if upper[0] { 1.0 } else { 0.0 },
            if upper[1] { 1.0 } else { 0.0 },
        ]);
        assert_eq!(
            mapping.transform_unit_to_real(&cell, xi).unwrap(),
            cell.vertices[local],
            "canonical vertex {local}"
        );
    }
}

#[test]
fn refined_cube_has_no_duplicate_interior_dofs() {
    let mut tria = FlatTriangulation::<3, 3>::unit_hypercube().unwrap();
    tria.refine_uniformly().unwrap(); // 2 x 2 x 2 cells, 3 x 3 x 3 vertices
    let mapping = MappingQ1::<3>::new();

    // ND0: one DoF per unique edge of the 3 x 3 x 3 vertex lattice.
    let nd = FeNedelec::<3>::new().unwrap();
    let dh_nd = DoFHandler::distribute_dofs(&tria, &nd, &mapping).unwrap();
    assert_eq!(dh_nd.n_dofs(), 54);
    assert_eq!(dh_nd.boundary_dofs().len(), 48);
    assert_unique_support_points(&dh_nd);
    for (dof, &occurrences) in dof_occurrences(&dh_nd).iter().enumerate() {
        if dh_nd.boundary_dofs().contains(&dof) {
            assert!(occurrences >= 1);
        } else {
            // Interior edges are surrounded by four hexahedra.
            assert_eq!(occurrences, 4, "edge DoF {dof}");
        }
    }

    // RT0: one DoF per unique face. Interior faces are shared by exactly two
    // cells, boundary faces belong to one.
    let rt = FeRaviartThomas::<3>::new().unwrap();
    let dh_rt = DoFHandler::distribute_dofs(&tria, &rt, &mapping).unwrap();
    assert_eq!(dh_rt.n_dofs(), 36);
    assert_eq!(dh_rt.boundary_dofs().len(), 24);
    assert_unique_support_points(&dh_rt);
    for (dof, &occurrences) in dof_occurrences(&dh_rt).iter().enumerate() {
        let expected = if dh_rt.boundary_dofs().contains(&dof) {
            1
        } else {
            2
        };
        assert_eq!(occurrences, expected, "face DoF {dof}");
    }
}

#[test]
fn scalar_dofs_keep_point_identity_and_unit_signs() {
    let mut tria = FlatTriangulation::<2, 2>::unit_hypercube().unwrap();
    tria.refine_uniformly().unwrap(); // 4 cells, 9 vertices
    let mapping = MappingQ1::<2>::new();

    let q1 = FeQ::<2>::new(1).unwrap();
    let dh_q1 = DoFHandler::distribute_dofs(&tria, &q1, &mapping).unwrap();
    // P1 has exactly one DoF per mesh vertex, shared by all incident cells.
    assert_eq!(dh_q1.n_dofs(), tria.n_vertices());
    assert_eq!(dh_q1.n_dofs(), 9);

    // Q2 also owns edge and cell-interior DoFs; scalar DoFs never flip.
    let q2 = FeQ::<2>::new(2).unwrap();
    let dh_q2 = DoFHandler::distribute_dofs(&tria, &q2, &mapping).unwrap();
    assert_eq!(dh_q2.n_dofs(), 25);
    for dh in [&dh_q1, &dh_q2] {
        for cell in 0..dh.n_cells() {
            assert!(
                dh.cell_dof_signs(cell).unwrap().iter().all(|&s| s == 1),
                "scalar DoF sign flipped in cell {cell}"
            );
        }
    }
}

#[test]
fn signed_prolongation_constraints_encode_negative_signs() {
    let tria = two_quads_rotated();
    let fe = FeNedelec::<2>::new().unwrap();
    let dh = DoFHandler::distribute_dofs(&tria, &fe, &MappingQ1::<2>::new()).unwrap();

    let n_dofs = dh.n_dofs();
    let ndpc = dh.dofs_per_cell();
    let mut constraints = dh.signed_prolongation_constraints().unwrap();
    assert_eq!(constraints.size(), dh.signed_prolongation_size());
    assert_eq!(constraints.size(), n_dofs + dh.n_cells() * ndpc);
    constraints.close().unwrap();

    let mut found_negative = false;
    for cell in 0..dh.n_cells() {
        for local in 0..ndpc {
            let (dof, sign) = dh.cell_dof(cell, local).unwrap();
            let line = constraints
                .get(n_dofs + cell * ndpc + local)
                .unwrap()
                .unwrap();
            assert_eq!(line.entries(), &[(dof, sign as f64)]);
            assert_eq!(line.inhomogeneity(), 0.0);
            found_negative |= sign == -1;
        }
    }
    assert!(found_negative, "the shared edge must carry a negative sign");
    assert_eq!(constraints.free_dofs(), (0..n_dofs).collect::<Vec<usize>>());

    // The same relation can be added to an existing, correctly sized object.
    let mut manual = AffineConstraints::<f64>::new(dh.signed_prolongation_size());
    dh.add_signed_prolongation(&mut manual).unwrap();
    manual.close().unwrap();
    assert_eq!(manual.size(), dh.signed_prolongation_size());
    let mut wrong_size = AffineConstraints::<f64>::new(3);
    assert!(dh.add_signed_prolongation(&mut wrong_size).is_err());

    // The primitive rejects signs other than +1/-1 and out-of-range masters.
    let mut empty = AffineConstraints::<f64>::new(2);
    assert!(empty.add_signed_identification(0, 1, 0).is_err());
    assert!(empty.add_signed_identification(0, 5, 1).is_err());
    empty.add_signed_identification(0, 1, -1).unwrap();
    empty.close().unwrap();
    assert_eq!(empty.get(0).unwrap().unwrap().entries(), &[(1, -1.0)]);
}

/// Finite element with a single continuous DoF on an arbitrary entity.
struct EntityFe<const DIM: usize> {
    entity: DofEntity,
    mapping: MappingKind,
    points: Vec<Point<DIM>>,
}

impl<const DIM: usize> FiniteElement<DIM> for EntityFe<DIM> {
    fn topology(&self) -> DofTopology {
        DofTopology::default()
    }

    fn n_dofs_per_cell(&self) -> usize {
        1
    }

    fn n_components(&self) -> usize {
        1
    }

    fn mapping_kind(&self) -> MappingKind {
        self.mapping
    }

    fn component_of_dof(&self, _i: usize) -> usize {
        0
    }

    fn support_points(&self) -> &[Point<DIM>] {
        &self.points
    }

    fn is_continuous(&self) -> bool {
        true
    }

    fn dof_entity(&self, _i: usize) -> DofEntity {
        self.entity
    }

    fn dof_mapping_kind(&self, _i: usize) -> MappingKind {
        self.mapping
    }

    fn shape_value(&self, _i: usize, _comp: usize, _xi: Point<DIM>) -> f64 {
        0.0
    }

    fn shape_grad(&self, _i: usize, _comp: usize, _xi: Point<DIM>) -> Tensor1<DIM> {
        Tensor1::zero()
    }
}

#[test]
fn invalid_entity_indices_return_errors() {
    let mesh = FlatTriangulation::<2, 2>::unit_hypercube().unwrap();
    let mapping = MappingQ1::<2>::new();

    // A quad has four edges and four faces.
    let bad_edge = EntityFe::<2> {
        entity: DofEntity::Edge(4, 0),
        mapping: MappingKind::PiolaCovariant,
        points: vec![Point([0.5, 0.5])],
    };
    assert!(DoFHandler::distribute_dofs(&mesh, &bad_edge, &mapping).is_err());

    let bad_face = EntityFe::<2> {
        entity: DofEntity::Face(4, 0),
        mapping: MappingKind::PiolaContravariant,
        points: vec![Point([0.5, 0.5])],
    };
    assert!(DoFHandler::distribute_dofs(&mesh, &bad_face, &mapping).is_err());

    // A line cell has no edges.
    let line = LineMesh::unit_interval(2).unwrap();
    let bad_line = EntityFe::<1> {
        entity: DofEntity::Edge(0, 0),
        mapping: MappingKind::PiolaCovariant,
        points: vec![Point([0.5])],
    };
    assert!(DoFHandler::distribute_dofs(&line, &bad_line, &MappingQ1::<1>::new()).is_err());

    // A valid entity is accepted.
    let good = EntityFe::<2> {
        entity: DofEntity::Edge(0, 0),
        mapping: MappingKind::PiolaCovariant,
        points: vec![Point([0.5, 0.0])],
    };
    assert!(DoFHandler::distribute_dofs(&mesh, &good, &mapping).is_ok());
}
