//! Integration tests for BVH spatial acceleration (`Bvh2`, `Bvh3`) and
//! 2D Lagrangian particle tracking (`ParticleHandler2d`).

use dealii_rust::base::{Point2, Point3};
use dealii_rust::field;
use dealii_rust::grid::{CellId, Mesh2};
use dealii_rust::hex::HexMesh;
use dealii_rust::quad::QuadMesh;
use dealii_rust::spatial::{Aabb2, Aabb3, Bvh2, Bvh3, ParticleHandler2d};
use dealii_rust::tetra::TetMesh;
use std::f64::consts::PI;

fn mesh2_cell_boxes(mesh: &Mesh2) -> Vec<Aabb2> {
    (0..mesh.cells().len())
        .map(|i| Aabb2::from_points(&mesh.cell_points(CellId(i)).unwrap()).unwrap())
        .collect()
}

fn quad_mesh_cell_boxes(mesh: &QuadMesh) -> Vec<Aabb2> {
    (0..mesh.cells().len())
        .map(|i| Aabb2::from_points(&mesh.cell_points(CellId(i)).unwrap()).unwrap())
        .collect()
}

fn tet_mesh_cell_boxes(mesh: &TetMesh) -> Vec<Aabb3> {
    (0..mesh.cells().len())
        .map(|i| Aabb3::from_points(&mesh.cell_points(CellId(i)).unwrap()).unwrap())
        .collect()
}

fn hex_mesh_cell_boxes(mesh: &HexMesh) -> Vec<Aabb3> {
    (0..mesh.cells().len())
        .map(|i| Aabb3::from_points(&mesh.cell_points(CellId(i)).unwrap()).unwrap())
        .collect()
}

fn brute_force_point_2d(boxes: &[Aabb2], p: Point2, tol: f64) -> Vec<usize> {
    boxes
        .iter()
        .enumerate()
        .filter(|(_, b)| b.expand(tol).contains_point(p))
        .map(|(i, _)| i)
        .collect()
}

fn brute_force_aabb_2d(boxes: &[Aabb2], query: Aabb2) -> Vec<usize> {
    boxes
        .iter()
        .enumerate()
        .filter(|(_, b)| b.intersects(query))
        .map(|(i, _)| i)
        .collect()
}

fn brute_force_point_3d(boxes: &[Aabb3], p: Point3, tol: f64) -> Vec<usize> {
    boxes
        .iter()
        .enumerate()
        .filter(|(_, b)| b.expand(tol).contains_point(p))
        .map(|(i, _)| i)
        .collect()
}

fn brute_force_aabb_3d(boxes: &[Aabb3], query: Aabb3) -> Vec<usize> {
    boxes
        .iter()
        .enumerate()
        .filter(|(_, b)| b.intersects(query))
        .map(|(i, _)| i)
        .collect()
}

/// Deterministic pseudo-random float in `[lo, hi]` using a linear congruential step.
fn lcg_unit(state: &mut u64) -> f64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    let top = (*state >> 11) as f64;
    top / ((1u64 << 53) as f64)
}

#[test]
fn bvh2_and_bvh3_match_exhaustive_linear_search() {
    let tri_mesh = Mesh2::unit_square(8).unwrap();
    let quad_mesh = QuadMesh::unit_square(8).unwrap();
    let hex_mesh = HexMesh::unit_cube(4).unwrap();
    let tet_mesh = TetMesh::unit_cube(3).unwrap();

    let tri_boxes = mesh2_cell_boxes(&tri_mesh);
    let quad_boxes = quad_mesh_cell_boxes(&quad_mesh);
    let hex_boxes = hex_mesh_cell_boxes(&hex_mesh);
    let tet_boxes = tet_mesh_cell_boxes(&tet_mesh);

    let tri_bvh = Bvh2::from_mesh2(&tri_mesh).unwrap();
    let quad_bvh = Bvh2::from_quad_mesh(&quad_mesh).unwrap();
    let hex_bvh = Bvh3::from_hex_mesh(&hex_mesh).unwrap();
    let tet_bvh = Bvh3::from_tet_mesh(&tet_mesh).unwrap();

    assert_eq!(tri_bvh.len(), tri_boxes.len());
    assert_eq!(quad_bvh.len(), quad_boxes.len());
    assert_eq!(hex_bvh.len(), hex_boxes.len());
    assert_eq!(tet_bvh.len(), tet_boxes.len());

    let mut rng = 0x1234_5678_9abc_def0u64;
    let tolerances = [0.0, 1e-12, 0.05];

    // 100 2D query points and 100 2D query AABBs (spanning inside, edges, and outside).
    for q_idx in 0..100 {
        let tol = tolerances[q_idx % tolerances.len()];
        let px = if q_idx % 10 == 0 {
            // Exact grid line hit to test boundary tie-breaking.
            (q_idx / 10) as f64 * 0.125
        } else {
            -0.2 + 1.4 * lcg_unit(&mut rng)
        };
        let py = -0.2 + 1.4 * lcg_unit(&mut rng);
        let pt2 = Point2 { x: px, y: py };

        assert_eq!(
            tri_bvh.query_point(pt2, tol),
            brute_force_point_2d(&tri_boxes, pt2, tol)
        );
        assert_eq!(
            quad_bvh.query_point(pt2, tol),
            brute_force_point_2d(&quad_boxes, pt2, tol)
        );

        let x0 = -0.2 + 1.3 * lcg_unit(&mut rng);
        let y0 = -0.2 + 1.3 * lcg_unit(&mut rng);
        let w = 0.01 + 0.45 * lcg_unit(&mut rng);
        let h = 0.01 + 0.45 * lcg_unit(&mut rng);
        let box2 = Aabb2::new([x0, y0], [x0 + w, y0 + h]).unwrap();

        assert_eq!(
            tri_bvh.query_aabb(box2),
            brute_force_aabb_2d(&tri_boxes, box2)
        );
        assert_eq!(
            quad_bvh.query_aabb(box2),
            brute_force_aabb_2d(&quad_boxes, box2)
        );
    }

    // 100 3D query points and 100 3D query AABBs.
    for q_idx in 0..100 {
        let tol = tolerances[q_idx % tolerances.len()];
        let px = if q_idx % 10 == 0 {
            (q_idx / 10) as f64 * 0.25
        } else {
            -0.2 + 1.4 * lcg_unit(&mut rng)
        };
        let py = -0.2 + 1.4 * lcg_unit(&mut rng);
        let pz = -0.2 + 1.4 * lcg_unit(&mut rng);
        let pt3 = Point3 {
            x: px,
            y: py,
            z: pz,
        };

        assert_eq!(
            hex_bvh.query_point(pt3, tol),
            brute_force_point_3d(&hex_boxes, pt3, tol)
        );
        assert_eq!(
            tet_bvh.query_point(pt3, tol),
            brute_force_point_3d(&tet_boxes, pt3, tol)
        );

        let x0 = -0.2 + 1.3 * lcg_unit(&mut rng);
        let y0 = -0.2 + 1.3 * lcg_unit(&mut rng);
        let z0 = -0.2 + 1.3 * lcg_unit(&mut rng);
        let dx = 0.01 + 0.45 * lcg_unit(&mut rng);
        let dy = 0.01 + 0.45 * lcg_unit(&mut rng);
        let dz = 0.01 + 0.45 * lcg_unit(&mut rng);
        let box3 = Aabb3::new([x0, y0, z0], [x0 + dx, y0 + dy, z0 + dz]).unwrap();

        assert_eq!(
            hex_bvh.query_aabb(box3),
            brute_force_aabb_3d(&hex_boxes, box3)
        );
        assert_eq!(
            tet_bvh.query_aabb(box3),
            brute_force_aabb_3d(&tet_boxes, box3)
        );
    }
}

#[test]
fn bvh_rejects_empty_and_nonfinite_boxes() {
    assert!(Bvh2::build(&[]).is_err());
    assert!(Bvh3::build(&[]).is_err());

    let valid2 = Aabb2::new([0.0, 0.0], [1.0, 1.0]).unwrap();
    let valid3 = Aabb3::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]).unwrap();

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(Aabb2::new([bad, 0.0], [1.0, 1.0]).is_err());
        assert!(Aabb2::new([0.0, 0.0], [1.0, bad]).is_err());
        assert!(Bvh2::build(&[
            valid2,
            Aabb2 {
                min: [bad, 0.0],
                max: [1.0, 1.0],
            },
        ])
        .is_err());
        assert!(Bvh2::build(&[Aabb2 {
            min: [0.0, 0.0],
            max: [1.0, bad],
        }])
        .is_err());

        assert!(Aabb3::new([0.0, bad, 0.0], [1.0, 1.0, 1.0]).is_err());
        assert!(Aabb3::new([0.0, 0.0, 0.0], [1.0, 1.0, bad]).is_err());
        assert!(Bvh3::build(&[
            valid3,
            Aabb3 {
                min: [0.0, bad, 0.0],
                max: [1.0, 1.0, 1.0],
            },
        ])
        .is_err());
        assert!(Bvh3::build(&[Aabb3 {
            min: [0.0, 0.0, 0.0],
            max: [1.0, 1.0, bad],
        }])
        .is_err());
    }

    // Inverted boxes (min > max) are also rejected.
    assert!(Aabb2::new([2.0, 0.0], [1.0, 1.0]).is_err());
    assert!(Aabb3::new([0.0, 2.0, 0.0], [1.0, 1.0, 1.0]).is_err());
    assert!(Bvh2::build(&[Aabb2 {
        min: [2.0, 0.0],
        max: [1.0, 1.0],
    }])
    .is_err());
    assert!(Bvh3::build(&[Aabb3 {
        min: [0.0, 0.0, 2.0],
        max: [1.0, 1.0, 1.0],
    }])
    .is_err());

    // Invalid queries against a valid BVH safely return empty results.
    let bvh2 = Bvh2::build(&[valid2]).unwrap();
    assert!(bvh2
        .query_point(
            Point2 {
                x: f64::NAN,
                y: 0.5,
            },
            0.0,
        )
        .is_empty());
    assert!(bvh2
        .query_point(Point2 { x: 0.5, y: 0.5 }, -1e-6)
        .is_empty());
    assert!(bvh2
        .query_aabb(Aabb2 {
            min: [0.8, 0.2],
            max: [0.2, 0.8],
        })
        .is_empty());
}

#[test]
fn particle_handler_locates_and_tracks_rigid_rotation() {
    let mesh = Mesh2::unit_square(8).unwrap();
    let mut handler = ParticleHandler2d::new(&mesh).unwrap();

    // Choose points away from grid lines so cell assignment is unambiguous.
    let initial_positions = [
        Point2 { x: 0.72, y: 0.53 },
        Point2 { x: 0.53, y: 0.72 },
        Point2 { x: 0.28, y: 0.47 },
        Point2 { x: 0.62, y: 0.31 },
        Point2 { x: 0.40, y: 0.65 },
    ];
    let mut initial_cells = Vec::with_capacity(initial_positions.len());

    for (idx, &pos) in initial_positions.iter().enumerate() {
        let property = (idx + 1) as f64 * 10.0;
        let id = handler.insert(pos, property).unwrap();
        assert_eq!(id, idx);

        let expected = field::locate(&mesh, pos, 1e-12)
            .unwrap()
            .map(|loc| loc.cell);
        assert!(expected.is_some());
        assert_eq!(handler.locate_cell(pos, 1e-12), expected);
        assert_eq!(handler.particles()[id].cell, expected);
        initial_cells.push(expected);
    }

    let omega = 2.0 * PI;
    let velocity = |p: Point2| [-(p.y - 0.5) * omega, (p.x - 0.5) * omega];

    // Advance by a quarter period (t = 0.25) using 250 RK2 steps.
    let dt = 0.001;
    for _ in 0..250 {
        let inside = handler.advect_rk2(velocity, dt).unwrap();
        assert_eq!(inside, initial_positions.len());
    }

    for (idx, &p0) in initial_positions.iter().enumerate() {
        let particle = handler.particles()[idx];
        // Quarter-turn clockwise? Actually v = (-dy, dx) * omega is counterclockwise by +pi/2:
        // (x - 0.5, y - 0.5) -> (-(y - 0.5), x - 0.5).
        let exact_quarter = Point2 {
            x: 0.5 - (p0.y - 0.5),
            y: 0.5 + (p0.x - 0.5),
        };
        let err =
            (particle.position.x - exact_quarter.x).hypot(particle.position.y - exact_quarter.y);
        assert!(
            err < 5e-5,
            "quarter-turn RK2 error too large for particle {}: {}",
            idx,
            err
        );
        let expected_cell = field::locate(&mesh, particle.position, 1e-12)
            .unwrap()
            .map(|loc| loc.cell);
        assert_eq!(particle.cell, expected_cell);
    }

    // Complete the remaining three-quarters of the full period (total 1000 steps, t = 1.0).
    for _ in 0..750 {
        let inside = handler.advect_rk2(velocity, dt).unwrap();
        assert_eq!(inside, initial_positions.len());
    }

    for (idx, &p0) in initial_positions.iter().enumerate() {
        let particle = handler.particles()[idx];
        assert_eq!(particle.id, idx);
        assert_eq!(particle.property, (idx + 1) as f64 * 10.0);
        let err = (particle.position.x - p0.x).hypot(particle.position.y - p0.y);
        assert!(
            err < 5e-5,
            "full-period RK2 error too large for particle {}: {}",
            idx,
            err
        );
        let expected_final = field::locate(&mesh, particle.position, 1e-12)
            .unwrap()
            .map(|loc| loc.cell);
        assert_eq!(particle.cell, expected_final);
        let _ = initial_cells[idx];
    }
}

#[test]
fn particle_handler_marks_exited_particles_as_none() {
    let mesh = Mesh2::unit_square(4).unwrap();
    let mut handler = ParticleHandler2d::new(&mesh).unwrap();

    let id0 = handler.insert(Point2 { x: 0.2, y: 0.5 }, 1.0).unwrap();
    let id1 = handler.insert(Point2 { x: 0.5, y: 0.5 }, 2.0).unwrap();
    let id2 = handler.insert(Point2 { x: 0.8, y: 0.5 }, 3.0).unwrap();
    let id3 = handler.insert(Point2 { x: 1.2, y: 0.5 }, 4.0).unwrap();

    assert!(handler.particles()[id0].cell.is_some());
    assert!(handler.particles()[id1].cell.is_some());
    assert!(handler.particles()[id2].cell.is_some());
    assert!(handler.particles()[id3].cell.is_none());

    let uniform_right = |_p: Point2| [1.0, 0.0];

    // Step 1: x -> [0.5, 0.8, 1.1, 1.5] -> 2 particles remain inside.
    let inside = handler.advect_rk2(uniform_right, 0.3).unwrap();
    assert_eq!(inside, 2);
    assert!(handler.particles()[id0].cell.is_some());
    assert!(handler.particles()[id1].cell.is_some());
    assert!(handler.particles()[id2].cell.is_none());
    assert!(handler.particles()[id3].cell.is_none());

    // Step 2: x -> [0.8, 1.1, 1.4, 1.8] -> 1 particle remains inside.
    let inside = handler.advect_rk2(uniform_right, 0.3).unwrap();
    assert_eq!(inside, 1);
    assert!(handler.particles()[id0].cell.is_some());
    assert!(handler.particles()[id1].cell.is_none());
    assert!(handler.particles()[id2].cell.is_none());
    assert!(handler.particles()[id3].cell.is_none());

    // Step 3: x -> [1.1, 1.4, 1.7, 2.1] -> all particles outside.
    let inside = handler.advect_rk2(uniform_right, 0.3).unwrap();
    assert_eq!(inside, 0);
    assert!(handler.particles().iter().all(|p| p.cell.is_none()));

    // Non-finite inputs are rejected cleanly.
    assert!(handler
        .insert(
            Point2 {
                x: f64::NAN,
                y: 0.5,
            },
            1.0,
        )
        .is_err());
    assert!(handler
        .insert(Point2 { x: 0.5, y: 0.5 }, f64::INFINITY)
        .is_err());
    assert!(handler.advect_rk2(uniform_right, f64::NAN).is_err());
    assert!(handler.advect_rk2(|_| [f64::NAN, 0.0], 0.1).is_err());
}
