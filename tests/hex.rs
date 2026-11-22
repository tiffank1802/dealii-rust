//! Q1 hexahedral geometry contracts (RFC-0007 §7, plan 007 steps 1-3).

use std::collections::BTreeSet;

use dealii_rust::base::Point3;
use dealii_rust::elliptic_hex::assemble_poisson;
use dealii_rust::grid::{CellId, VertexId};
use dealii_rust::hex::{
    shape_values, HexMesh, TrilinearHex, UniformRefinement, HEX_EDGE_VERTICES, HEX_FACE_VERTICES,
    REFERENCE_CORNERS,
};
use dealii_rust::lac::{conjugate_gradient, CgOptions};
use dealii_rust::quadrature::hex_degree_5;

fn p(x: f64, y: f64, z: f64) -> Point3 {
    Point3 { x, y, z }
}

/// Canonical reference corners in the documented deal.II / VTK order:
/// bottom face counterclockwise, then the top face in the same pattern.
fn reference_corners() -> [Point3; 8] {
    [
        p(0.0, 0.0, 0.0),
        p(1.0, 0.0, 0.0),
        p(1.0, 1.0, 0.0),
        p(0.0, 1.0, 0.0),
        p(0.0, 0.0, 1.0),
        p(1.0, 0.0, 1.0),
        p(1.0, 1.0, 1.0),
        p(0.0, 1.0, 1.0),
    ]
}

fn one_cell_mesh(vertices: [Point3; 8]) -> HexMesh {
    HexMesh::new(
        vertices.to_vec(),
        vec![[
            VertexId(0),
            VertexId(1),
            VertexId(2),
            VertexId(3),
            VertexId(4),
            VertexId(5),
            VertexId(6),
            VertexId(7),
        ]],
    )
    .expect("one-cell hex mesh must be valid")
}

fn reference_bits(reference: Point3) -> [usize; 3] {
    [
        reference.x as usize,
        reference.y as usize,
        reference.z as usize,
    ]
}

/// Octant bits of the child adjacent to canonical parent corner `child`.
fn child_bits(child: usize) -> [usize; 3] {
    reference_bits(REFERENCE_CORNERS[child])
}

fn child_of_bits(bits: [usize; 3]) -> usize {
    REFERENCE_CORNERS
        .iter()
        .position(|corner| reference_bits(*corner) == bits)
        .expect("octant bits must match a canonical corner")
}

fn cell_volume(mesh: &HexMesh, id: CellId) -> f64 {
    let cell = mesh.hex(id).unwrap();
    hex_degree_5()
        .iter()
        .map(|q| q.weight * cell.determinant(q.point).unwrap())
        .sum()
}

fn sub3(a: Point3, b: Point3) -> [f64; 3] {
    [a.x - b.x, a.y - b.y, a.z - b.z]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Skewed, non-parallelepiped cell: v1 + v3 - v0 != v2, and the side faces
/// are non-planar because their x-coordinate changes with z.
fn skewed_vertices() -> [Point3; 8] {
    [
        p(0.0, 0.0, 0.0),
        p(1.0, 0.0, 0.0),
        p(1.1, 1.0, 0.0),
        p(0.1, 0.9, 0.0),
        p(0.0, 0.0, 1.0),
        p(1.0, 0.0, 1.0),
        p(1.2, 1.1, 1.0),
        p(0.2, 1.0, 1.0),
    ]
}

#[test]
fn hex_shape_values_nodal_and_partition_of_unity() {
    for point in [
        p(0.0, 0.0, 0.0),
        p(0.5, 0.5, 0.5),
        p(0.2, 0.7, 0.4),
        p(1.0, 1.0, 1.0),
    ] {
        let values = shape_values(point);
        let sum: f64 = values.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-12,
            "shape functions sum to {} at {:?}",
            sum,
            point
        );
        assert!(values.iter().all(|v| *v >= 0.0 && *v <= 1.0));
    }

    let corners = reference_corners();
    for (j, corner) in corners.iter().enumerate() {
        let values = shape_values(*corner);
        for (i, value) in values.iter().enumerate() {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (value - expected).abs() < 1e-14,
                "N_{}({:?}) = {}, expected {}",
                i,
                corner,
                value,
                expected
            );
        }
    }
}

#[test]
fn hex_trilinear_map_reproduces_corners_and_has_positive_sampled_jacobian() {
    let vertices = skewed_vertices();
    // Prove the cell is genuinely non-parallelepiped, not an affine box.
    assert!(
        (vertices[1].y + vertices[3].y - vertices[0].y - vertices[2].y).abs() > 1e-12,
        "test cell must be a non-parallelepiped"
    );
    let cell = TrilinearHex::new(vertices).expect("skewed trilinear hex must be valid");

    let corners = reference_corners();
    for (i, corner) in corners.iter().enumerate() {
        let mapped = cell.map(*corner).unwrap();
        assert!(
            (mapped.x - vertices[i].x).abs() < 1e-12
                && (mapped.y - vertices[i].y).abs() < 1e-12
                && (mapped.z - vertices[i].z).abs() < 1e-12,
            "corner {} maps to {:?}, expected {:?}",
            i,
            mapped,
            vertices[i]
        );
    }

    // Sample the same three families HexMesh uses: 8 corners, 6 face centres
    // and the 27 Gauss points from quadrature::hex_degree_5().
    let mut samples = corners.to_vec();
    for face in [
        [0usize, 4, 7, 3],
        [1, 2, 6, 5],
        [0, 1, 5, 4],
        [3, 7, 6, 2],
        [0, 3, 2, 1],
        [4, 5, 6, 7],
    ] {
        let mut centre = p(0.0, 0.0, 0.0);
        for &local in &face {
            centre.x += corners[local].x / 4.0;
            centre.y += corners[local].y / 4.0;
            centre.z += corners[local].z / 4.0;
        }
        samples.push(centre);
    }
    for quadrature_point in hex_degree_5().iter() {
        samples.push(quadrature_point.point);
    }
    assert_eq!(samples.len(), 41);

    for point in &samples {
        let determinant = cell.determinant(*point).unwrap();
        assert!(
            determinant.is_finite() && determinant > 0.0,
            "det J at {:?} = {}",
            point,
            determinant
        );
    }

    // The determinant must really vary: a constant-value check cannot detect a
    // broken trilinear term on this skewed cell.
    let at_centre = cell.determinant(p(0.5, 0.5, 0.5)).unwrap();
    let at_corner = cell.determinant(corners[0]).unwrap();
    assert!(
        (at_centre - at_corner).abs() > 1e-6,
        "skewed-cell determinant must not be constant"
    );
}

#[test]
fn hex_geometry_rejects_inverted_degenerate_and_nonfinite_cells() {
    TrilinearHex::new(skewed_vertices()).expect("valid baseline must be accepted");
    let baseline_mesh = HexMesh::unit_cube(2).unwrap();
    assert_eq!(baseline_mesh.vertices().len(), 27);
    assert_eq!(baseline_mesh.cells().len(), 8);

    let mut inverted = skewed_vertices();
    inverted.swap(1, 3);
    let inverted_error = TrilinearHex::new(inverted).unwrap_err().to_string();
    assert!(
        inverted_error.contains("inverted"),
        "unexpected error: {}",
        inverted_error
    );

    let mut collapsed = skewed_vertices();
    collapsed[1] = collapsed[0];
    let collapsed_error = TrilinearHex::new(collapsed).unwrap_err().to_string();
    assert!(
        collapsed_error.contains("edge"),
        "unexpected error: {}",
        collapsed_error
    );

    let mut nonfinite = skewed_vertices();
    nonfinite[4].x = f64::NAN;
    let nonfinite_error = TrilinearHex::new(nonfinite).unwrap_err().to_string();
    assert!(
        nonfinite_error.contains("finite"),
        "unexpected error: {}",
        nonfinite_error
    );

    let vertices = HexMesh::unit_cube(1).unwrap().vertices().to_vec();
    let good = [
        VertexId(0),
        VertexId(1),
        VertexId(2),
        VertexId(3),
        VertexId(4),
        VertexId(5),
        VertexId(6),
        VertexId(7),
    ];
    let mut out_of_range = good;
    out_of_range[0] = VertexId(vertices.len());
    let index_error = HexMesh::new(vertices.clone(), vec![out_of_range])
        .unwrap_err()
        .to_string();
    assert!(
        index_error.contains("out of bounds"),
        "unexpected error: {}",
        index_error
    );

    let mut repeated = good;
    repeated[1] = repeated[0];
    let repeated_error = HexMesh::new(vertices, vec![repeated])
        .unwrap_err()
        .to_string();
    assert!(
        repeated_error.contains("repeated"),
        "unexpected error: {}",
        repeated_error
    );

    let messages = [
        inverted_error,
        collapsed_error,
        nonfinite_error,
        index_error,
        repeated_error,
    ];
    for i in 0..messages.len() {
        for j in (i + 1)..messages.len() {
            assert_ne!(
                messages[i], messages[j],
                "validation errors must be distinct"
            );
        }
    }
}

#[test]
fn hex_degree_5_exact_for_monoms_through_degree_five_per_axis() {
    let rule = hex_degree_5();
    assert_eq!(rule.len(), 27, "tensor rule must have 27 points");

    let weight_sum: f64 = rule.iter().map(|q| q.weight).sum();
    assert!(
        (weight_sum - 1.0).abs() < 1e-12,
        "weights sum to {}, expected 1",
        weight_sum
    );
    for q in rule.iter() {
        assert!(
            q.weight.is_finite() && q.weight > 0.0,
            "non-finite or non-positive weight: {:?}",
            q
        );
        assert!(
            q.point.x.is_finite() && q.point.y.is_finite() && q.point.z.is_finite(),
            "non-finite quadrature point: {:?}",
            q
        );
    }

    // All 216 monomials, including the mixed high-order case (5, 5, 5): a
    // wrong axis ordering or a truncated tensor product fails here, whereas a
    // constant-only check would be vacuous.
    for i in 0..=5 {
        for j in 0..=5 {
            for k in 0..=5 {
                let actual: f64 = rule
                    .iter()
                    .map(|q| q.weight * q.point.x.powi(i) * q.point.y.powi(j) * q.point.z.powi(k))
                    .sum();
                let expected = 1.0 / (((i + 1) * (j + 1) * (k + 1)) as f64);
                assert!(
                    (actual - expected).abs() < 1e-12,
                    "xi^{} eta^{} zeta^{}: {} != {}",
                    i,
                    j,
                    k,
                    actual,
                    expected
                );
            }
        }
    }
}

#[test]
fn hex_unit_cube_has_six_faces_and_twelve_edges() {
    let mesh = HexMesh::unit_cube(1).unwrap();
    assert_eq!(mesh.vertices().len(), 8);
    assert_eq!(mesh.cells().len(), 1);
    assert_eq!(mesh.boundary_faces().len(), 6);
    assert_eq!(mesh.boundary_edges().len(), 12);
    assert_eq!(
        mesh.boundary_vertices(),
        &(0..8).map(VertexId).collect::<Vec<_>>()
    );

    let cell = mesh.cells()[0];
    let mut expected_faces = HEX_FACE_VERTICES
        .iter()
        .map(|&face| {
            let mut ids = face.map(|local| cell[local]);
            ids.sort();
            ids
        })
        .collect::<Vec<_>>();
    let mut actual_faces = mesh
        .cell_faces(CellId(0))
        .unwrap()
        .iter()
        .map(|face| {
            let mut ids = *face;
            ids.sort();
            ids
        })
        .collect::<Vec<_>>();
    expected_faces.sort();
    actual_faces.sort();
    assert_eq!(actual_faces, expected_faces);

    let mut expected_edges = HEX_EDGE_VERTICES
        .iter()
        .map(|&edge| {
            let mut ids = edge.map(|local| cell[local]);
            ids.sort();
            ids
        })
        .collect::<Vec<_>>();
    let mut actual_edges = mesh
        .cell_edges(CellId(0))
        .unwrap()
        .iter()
        .map(|edge| {
            let mut ids = *edge;
            ids.sort();
            ids
        })
        .collect::<Vec<_>>();
    expected_edges.sort();
    actual_edges.sort();
    assert_eq!(actual_edges, expected_edges);

    for face in mesh.boundary_faces() {
        let mut sorted = *face;
        sorted.sort();
        assert!(sorted.windows(2).all(|pair| pair[0] != pair[1]));
    }

    // A 2x2x2 cube has 24 boundary faces, 24 boundary edge segments and one
    // interior vertex, so all 26 other vertices lie on the boundary.
    let grid = HexMesh::unit_cube(2).unwrap();
    assert_eq!(grid.boundary_faces().len(), 24);
    assert_eq!(grid.boundary_edges().len(), 24);
    assert_eq!(grid.boundary_vertices().len(), 26);
}

#[test]
fn hex_uniform_refinement_eight_children_conserve_volume() {
    let skewed = skewed_vertices();
    let skewed_hex = TrilinearHex::new(skewed).unwrap();
    assert!(
        (skewed_hex.determinant(p(0.0, 0.0, 0.0)).unwrap()
            - skewed_hex.determinant(p(1.0, 1.0, 1.0)).unwrap())
        .abs()
            > 1e-6,
        "test cell must be genuinely non-affine"
    );

    for (label, vertices) in [
        ("affine", reference_corners()),
        ("non-parallelepiped", skewed),
    ] {
        let parent = one_cell_mesh(vertices);
        let refinement = UniformRefinement::new(&parent).unwrap();
        let fine = refinement.mesh();
        let children = refinement.children(CellId(0)).unwrap();
        let mut unique = BTreeSet::new();
        for &child in children.iter() {
            assert!(unique.insert(child), "duplicate child id");
            assert_eq!(refinement.parent_cell(child).unwrap(), CellId(0));
        }
        assert_eq!(fine.cells().len(), 8);
        assert_eq!(fine.vertices().len() - parent.vertices().len(), 19);
        assert!(refinement.children(CellId(1)).is_err());
        assert!(refinement.parent_cell(CellId(8)).is_err());

        let coarse_volume = cell_volume(&parent, CellId(0));
        let child_volume: f64 = children.iter().map(|&id| cell_volume(fine, id)).sum();
        assert!(coarse_volume > 0.0);
        assert!(
            (coarse_volume - child_volume).abs() < 1e-13,
            "{}: parent volume {}, children volume {}",
            label,
            coarse_volume,
            child_volume
        );
    }
}

#[test]
fn hex_uniform_refinement_prolongates_parent_q1_exactly() {
    let vertices = skewed_vertices();
    let parent = one_cell_mesh(vertices);
    let refinement = UniformRefinement::new(&parent).unwrap();
    let fine = refinement.mesh();

    // A non-symmetric nodal pattern is a genuine Q1 field; a constant would
    // only test the shape-function partition of unity.
    let parent_values = [0.0_f64, 1.3, -0.7, 2.1, -1.9, 0.4, 3.2, -2.5];
    let fine_values = refinement.prolongate_q1(&parent_values).unwrap();
    assert_eq!(fine_values.len(), fine.vertices().len());
    assert!(refinement.prolongate_q1(&parent_values[..7]).is_err());
    let mut nonfinite = parent_values;
    nonfinite[0] = f64::NAN;
    assert!(refinement.prolongate_q1(&nonfinite).is_err());

    // The cell centre is an ordinary free interior DoF: none of the 19 new
    // vertices carries slave machinery, and its interpolation value is the
    // eight-corner mean.
    let mut centre = p(0.0, 0.0, 0.0);
    for vertex in vertices.iter() {
        centre.x += vertex.x / 8.0;
        centre.y += vertex.y / 8.0;
        centre.z += vertex.z / 8.0;
    }
    let centre_id = fine
        .vertices()
        .iter()
        .position(|point| {
            (point.x - centre.x).abs() < 1e-12
                && (point.y - centre.y).abs() < 1e-12
                && (point.z - centre.z).abs() < 1e-12
        })
        .expect("cell centre must be a refined vertex");
    let centre_mean: f64 = parent_values.iter().sum::<f64>() / 8.0;
    assert!((fine_values[centre_id] - centre_mean).abs() < 1e-12);

    let children = refinement.children(CellId(0)).unwrap();
    let rule = hex_degree_5();
    for child in 0..8 {
        let bits = child_bits(child);
        let cell = fine.cells()[children[child].0];
        for q in rule.iter() {
            let parent_reference = p(
                0.5 * (bits[0] as f64 + q.point.x),
                0.5 * (bits[1] as f64 + q.point.y),
                0.5 * (bits[2] as f64 + q.point.z),
            );
            let coarse: f64 = shape_values(parent_reference)
                .iter()
                .zip(parent_values.iter())
                .map(|(n, value)| n * value)
                .sum();
            let fine_value: f64 = shape_values(q.point)
                .iter()
                .zip(cell.iter())
                .map(|(n, id)| n * fine_values[id.0])
                .sum();
            assert!(
                (fine_value - coarse).abs() < 1e-12,
                "child {} Gauss point {:?}: fine {} != coarse {}",
                child,
                q.point,
                fine_value,
                coarse
            );
        }
    }
}

#[test]
fn hex_child_face_trace_matches_parent_on_nonplanar_face() {
    let vertices = skewed_vertices();
    let face = HEX_FACE_VERTICES[0]; // xi = 0, canonical corners [0, 4, 7, 3].

    // A genuine warped face: corner 3 is off the plane through 0, 4 and 7.
    let normal = cross3(
        sub3(vertices[face[0]], vertices[face[1]]),
        sub3(vertices[face[0]], vertices[face[2]]),
    );
    let deviation =
        dot3(normal, sub3(vertices[face[0]], vertices[face[3]])) / dot3(normal, normal).sqrt();
    assert!(
        deviation.abs() > 1e-6,
        "parent face must be non-planar, got distance {}",
        deviation
    );

    // The primary RFC-0007 §3 trap: on this face the four-corner mean must
    // differ from a two-diagonal-corner mean, so a two-master rule is visible.
    let parent_values = [0.0_f64, 1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 49.0];
    let four_corner = face.iter().map(|&local| parent_values[local]).sum::<f64>() / 4.0;
    let two_corner = 0.5 * (parent_values[face[0]] + parent_values[face[2]]);
    assert!(
        (four_corner - two_corner).abs() > 1e-6,
        "two-corner mean must differ from four-corner mean on this face"
    );

    let parent = one_cell_mesh(vertices);
    let refinement = UniformRefinement::new(&parent).unwrap();
    let fine = refinement.mesh();
    let children = refinement.children(CellId(0)).unwrap();
    let fine_values = refinement.prolongate_q1(&parent_values).unwrap();
    let parent_hex = parent.hex(CellId(0)).unwrap();

    // All four child sub-faces of the parent face: octant bits (0, by, bz).
    for by in 0..2 {
        for bz in 0..2 {
            let child = child_of_bits([0, by, bz]);
            let child_id = children[child];
            let child_hex = fine.hex(child_id).unwrap();
            let cell = fine.cells()[child_id.0];
            for si in 0..=2 {
                for ti in 0..=2 {
                    let s = si as f64 / 2.0;
                    let t = ti as f64 / 2.0;
                    let parent_reference = p(0.0, 0.5 * (by as f64 + s), 0.5 * (bz as f64 + t));
                    let child_reference = p(0.0, s, t);
                    let parent_trace: f64 = shape_values(parent_reference)
                        .iter()
                        .zip(parent_values.iter())
                        .map(|(n, value)| n * value)
                        .sum();
                    let child_trace: f64 = shape_values(child_reference)
                        .iter()
                        .zip(cell.iter())
                        .map(|(n, id)| n * fine_values[id.0])
                        .sum();
                    assert!(
                        (child_trace - parent_trace).abs() < 1e-12,
                        "sub-face {} at ({}, {}): child {} != parent {}",
                        child,
                        s,
                        t,
                        child_trace,
                        parent_trace
                    );

                    // The dyadic sub-face reproduces the warped parent geometry.
                    let coarse_point = parent_hex.map(parent_reference).unwrap();
                    let fine_point = child_hex.map(child_reference).unwrap();
                    assert!(
                        (coarse_point.x - fine_point.x).abs() < 1e-12
                            && (coarse_point.y - fine_point.y).abs() < 1e-12
                            && (coarse_point.z - fine_point.z).abs() < 1e-12,
                        "sub-face {} geometry mismatch at ({}, {})",
                        child,
                        s,
                        t
                    );
                }
            }
        }
    }
}

/// RFC-0007 §7 convergence contract: `u = xyz` has the varying flux
/// `∇u = (yz, xz, xy)`, so no quadrature point collapses to a constant-field
/// weight sum. The nodal warp makes each cell genuinely trilinear: on a straight
/// unit cube `xyz` lies in the Q1 space exactly and a convergence test would be
/// vacuous. L2 is assembled by direct 27-point quadrature through the Q1 map,
/// with Dirichlet values taken from the exact solution at boundary vertices.
#[test]
fn hex_conforming_poisson_manufactured_solution_converges() {
    let exact = |q: Point3| q.x * q.y * q.z;
    let source = |_q: Point3| 0.0;
    let warp = |q: Point3| {
        let (sx, sy, sz) = (
            (std::f64::consts::PI * q.x).sin(),
            (std::f64::consts::PI * q.y).sin(),
            (std::f64::consts::PI * q.z).sin(),
        );
        p(
            q.x + 0.1 * sy * sz,
            q.y + 0.08 * sx * sz,
            q.z + 0.12 * sx * sy,
        )
    };

    let mut errors = Vec::new();
    for n in [2usize, 4, 8, 16] {
        let side = n + 1;
        let mut vertices = Vec::with_capacity(side * side * side);
        for k in 0..side {
            for j in 0..side {
                for i in 0..side {
                    vertices.push(warp(p(
                        i as f64 / n as f64,
                        j as f64 / n as f64,
                        k as f64 / n as f64,
                    )));
                }
            }
        }
        let index = |i: usize, j: usize, k: usize| VertexId((k * side + j) * side + i);
        let mut cells = Vec::with_capacity(n * n * n);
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
        let mesh = HexMesh::new(vertices, cells).expect("warped uniform hex mesh must be valid");

        // A constant Jacobian would make the flux samples degenerate; prove the
        // cell is genuinely non-affine before trusting the solve.
        let cell = mesh.hex(CellId(0)).unwrap();
        let at_origin = cell.determinant(p(0.0, 0.0, 0.0)).unwrap();
        let at_far_corner = cell.determinant(p(1.0, 1.0, 1.0)).unwrap();
        assert!(
            (at_origin - at_far_corner).abs() > 1e-8,
            "warped cell determinant must vary: {} vs {}",
            at_origin,
            at_far_corner
        );

        let (matrix, rhs) = assemble_poisson(&mesh, source, exact).unwrap();
        let options = CgOptions {
            relative_tolerance: 1e-12,
            absolute_tolerance: 1e-13,
            ..CgOptions::default()
        };
        let (u, _report) = conjugate_gradient(&matrix, &rhs, options).unwrap();
        assert_eq!(u.len(), mesh.vertices().len());

        // Direct L2: map the 27 reference points through each Q1 cell, evaluate
        // the discrete field from its nodal values and integrate the squared
        // error with the determinant and the tensor weight.
        let rule = hex_degree_5();
        let mut integral = 0.0;
        for (index, connectivity) in mesh.cells().iter().enumerate() {
            let map = mesh.hex(CellId(index)).unwrap();
            for q in rule.iter() {
                let physical = map.map(q.point).unwrap();
                let determinant = map.determinant(q.point).unwrap();
                let shapes = shape_values(q.point);
                let u_h: f64 = (0..8).map(|i| shapes[i] * u[connectivity[i].0]).sum();
                let error = u_h - exact(physical);
                integral += q.weight * determinant * error * error;
            }
        }
        let l2 = integral.sqrt();
        assert!(l2.is_finite() && l2 > 0.0, "level {}: L2 = {}", n, l2);
        errors.push(l2);
    }

    let ratios: Vec<f64> = errors.windows(2).map(|pair| pair[1] / pair[0]).collect();
    println!(
        "hex conforming Poisson L2 errors: {:?}; h-halving ratios: {:?}",
        errors, ratios
    );
    assert!(ratios.len() >= 2, "need at least three levels");
    for (index, &ratio) in ratios.iter().enumerate() {
        assert!(
            ratio > 0.20 && ratio < 0.35,
            "Q1 L2 ratio at level {} is {} (expected near 0.25): {:?}",
            index,
            ratio,
            ratios
        );
    }
    for pair in ratios.windows(2) {
        assert!(
            pair[1] < pair[0],
            "successive ratios must strictly decrease: {:?}",
            ratios
        );
    }
}

/// The private face helper is reached through cell validation, so an
/// integration test samples the same four dyadic patches through the public Q1
/// map and checks the sampled data the helper stores for a future estimator.
#[test]
fn hex_face_geometry_helper_area_and_normal_sampled_on_warped_face() {
    let vertices = skewed_vertices();
    let face = HEX_FACE_VERTICES[0]; // xi = 0, canonical corners [0, 4, 7, 3].
    let corners = face.map(|local| vertices[local]);
    let plane_normal = cross3(sub3(corners[0], corners[1]), sub3(corners[0], corners[2]));
    let deviation =
        dot3(plane_normal, sub3(corners[0], corners[3])) / dot3(plane_normal, plane_normal).sqrt();

    // The private helper runs inside validation; a non-planar face is legal
    // and must be accepted, not rejected by a flat-face shortcut.
    let _mesh = one_cell_mesh(vertices);
    let cell = TrilinearHex::new(vertices).unwrap();

    // On face xi = 0 with cycle [0, 4, 7, 3], local (s, t) corresponds to
    // reference (xi=0, eta=t, zeta=s). Sample four dyadic patch centres by
    // central differences of the public trilinear map, giving one local area
    // |F_s x F_t|/4 and one outward unit normal per patch.
    let sampled = |s: f64, t: f64| -> ([f64; 3], f64) {
        let h = 1e-4;
        let plus_s = cell.map(p(0.0, t, s + h)).unwrap();
        let minus_s = cell.map(p(0.0, t, s - h)).unwrap();
        let plus_t = cell.map(p(0.0, t + h, s)).unwrap();
        let minus_t = cell.map(p(0.0, t - h, s)).unwrap();
        let ds = [
            (plus_s.x - minus_s.x) / (2.0 * h),
            (plus_s.y - minus_s.y) / (2.0 * h),
            (plus_s.z - minus_s.z) / (2.0 * h),
        ];
        let dt = [
            (plus_t.x - minus_t.x) / (2.0 * h),
            (plus_t.y - minus_t.y) / (2.0 * h),
            (plus_t.z - minus_t.z) / (2.0 * h),
        ];
        let n = cross3(ds, dt);
        let length = dot3(n, n).sqrt();
        ([n[0] / length, n[1] / length, n[2] / length], 0.25 * length)
    };

    let expected_outward = [-1.0, 0.0, 0.0]; // canonical xi = 0 face
    let mut samples = Vec::new();
    for &(s, t) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)].iter() {
        let (normal, area) = sampled(s, t);
        assert!(
            normal.iter().all(|value| value.is_finite()) && area.is_finite() && area > 0.0,
            "patch ({}, {}): normal {:?}, area {}",
            s,
            t,
            normal,
            area
        );
        assert!(
            (dot3(normal, normal) - 1.0).abs() < 1e-9,
            "patch ({}, {}): sampled normal {:?} is not unit length",
            s,
            t,
            normal
        );
        assert!(
            dot3(normal, expected_outward) > 0.0,
            "patch ({}, {}): sampled normal {:?} is not outward",
            s,
            t,
            normal
        );
        samples.push((normal, area));
    }

    // A warped face has different area and normal at distinct locations: a
    // flat-face closed form would make both spreads zero and is not enough
    // for the future split-face estimator.
    let areas: Vec<f64> = samples.iter().map(|(_, area)| *area).collect();
    let min_area = areas.iter().copied().fold(f64::INFINITY, f64::min);
    let max_area = areas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max_area - min_area > 1e-6,
        "sampled area must vary on a warped face (deviation {}): {:?}",
        deviation,
        areas
    );
    let nx: Vec<f64> = samples.iter().map(|(normal, _)| normal[0]).collect();
    let min_nx = nx.iter().copied().fold(f64::INFINITY, f64::min);
    let max_nx = nx.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max_nx - min_nx > 1e-6,
        "sampled normal must vary on a warped face (deviation {}): {:?}",
        deviation,
        nx
    );

    // Checked last so that a flattened fixture fails the sampling-variation
    // assertions above rather than this non-vacuity guard.
    assert!(
        deviation.abs() > 1e-6,
        "test face must be genuinely non-planar, got {}",
        deviation
    );
}
