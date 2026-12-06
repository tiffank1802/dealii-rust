#![forbid(unsafe_code)]

//! Canonical local ordering of hypercube vertices, edges, and faces
//! (`v2::grid`).
//!
//! [`FlatTriangulation`](crate::grid::FlatTriangulation) stores each cell's
//! vertices in hypercube bit order (bit `k` selects the upper end of axis `k`).
//! Public geometry accessors expose the authentic deal.II 9.9 convention
//! (`GeometryInfo`), which is exactly that lexicographic order:
//!
//! - Vertices are lexicographic with `x` fastest: in 2D `0 = (0, 0)`,
//!   `1 = (1, 0)`, `2 = (0, 1)`, `3 = (1, 1)`; in 3D the same rule extends to
//!   `z`, and higher axes follow the plain bit rule.
//! - Faces are `2 * axis + side` (`side = 0` lower, `side = 1` upper). In 2D
//!   the lines therefore follow the normals `-x, +x, -y, +y`, matching
//!   `GeometryInfo<2>::line_to_cell_vertices = {{0, 2}, {1, 3}, {0, 1}, {2, 3}}`.
//! - Lines (edges) follow `GeometryInfo` as well: in 2D the four lines above,
//!   each directed lower->upper along its free axis; in 3D they are face-major,
//!   all lines of `z = 0` in 2D order, then `z = 1`, then the vertical lines
//!   `{0, 4}, {1, 5}, {2, 6}, {3, 7}`.
//!
//! Storage already uses this bit order, so the vertex and face conversions are
//! the identity; the edge helpers decode the `GeometryInfo` line table.

/// Upper-end flags of canonical local vertex `local`.
///
/// `upper[axis]` is `true` when the vertex sits at coordinate `1` on `axis`
/// and `false` at coordinate `0`. Vertices are lexicographic with axis 0
/// fastest, so this is exactly the binary representation of `local`.
pub const fn local_vertex_upper<const DIM: usize>(local: usize) -> [bool; DIM] {
    let mut upper = [false; DIM];
    let mut axis = 0;
    while axis < DIM {
        upper[axis] = ((local >> axis) & 1) != 0;
        axis += 1;
    }
    upper
}

/// Canonical local vertex index of the vertex with the given upper-end flags.
pub const fn local_vertex_from_upper<const DIM: usize>(upper: [bool; DIM]) -> usize {
    let mut local = 0;
    let mut axis = 0;
    while axis < DIM {
        if upper[axis] {
            local |= 1usize << axis;
        }
        axis += 1;
    }
    local
}

/// Storage (hypercube bit) index of canonical local vertex `local`.
///
/// The canonical deal.II order is the storage order, so this is the identity.
pub const fn local_vertex_to_storage<const DIM: usize>(local: usize) -> usize {
    local
}

/// Canonical local index of the vertex stored at hypercube bit index `storage`.
///
/// The canonical deal.II order is the storage order, so this is the identity.
pub const fn storage_vertex_to_local<const DIM: usize>(storage: usize) -> usize {
    storage
}

/// Axis and side of canonical local face `local_face`.
///
/// `side` is `0` on the lower face of `axis` and `1` on the upper face, matching
/// `GeometryInfo`'s `2 * axis + side` numbering in every dimension.
pub const fn local_face_axis_side<const DIM: usize>(local_face: usize) -> (usize, usize) {
    (local_face / 2, local_face % 2)
}

/// Index of canonical local face `local_face` in the `2 * axis + side`
/// storage order used by the face table.
pub const fn local_face_storage_index<const DIM: usize>(local_face: usize) -> usize {
    let (axis, side) = local_face_axis_side::<DIM>(local_face);
    2 * axis + side
}

/// Free axis of canonical local edge (line) `edge`.
///
/// This follows `GeometryInfo`'s line numbering: in 3D the four lines of each
/// `z` plane come first in 2D order, then the vertical lines.
pub const fn local_edge_axis<const DIM: usize>(edge: usize) -> usize {
    if DIM == 2 {
        // Lines are `2 * normal_axis + side`; the free axis is the other one.
        return 1 - edge / 2;
    }
    if DIM == 3 {
        if edge < 8 {
            // In-plane lines of the z = 0 and z = 1 faces, in 2D order.
            return 1 - (edge % 4) / 2;
        }
        // Vertical lines joining the two z planes.
        return 2;
    }
    // 1D and dimensions where GeometryInfo defines no line table: keep the
    // tensor-product classification `axis * 2^(DIM-1) + fixed`.
    edge / (1usize << (DIM - 1))
}

/// Fixed-endpoint bits of canonical local edge (line) `edge`.
///
/// Bit `k` selects the upper end of the `k`-th axis among the axes other than
/// the free axis, in ascending axis order.
pub const fn local_edge_fixed_bits<const DIM: usize>(edge: usize) -> usize {
    if DIM == 2 {
        // The only other axis is the line's normal axis.
        return edge % 2;
    }
    if DIM == 3 {
        if edge < 8 {
            // The in-plane 2D line fixes its normal coordinate (`side`) and
            // the z coordinate of its plane; axes 0 or 1 come first, then z.
            let slice = edge / 4;
            let in_plane = edge % 4;
            return (in_plane % 2) + 2 * slice;
        }
        // A vertical line is fixed by the 2D vertex below it (x fastest).
        return edge - 8;
    }
    edge % (1usize << (DIM - 1))
}

/// Canonical local edge (line) index with free axis `axis` and fixed bits
/// `fixed_bits`, the inverse of [`local_edge_axis`] and
/// [`local_edge_fixed_bits`].
///
/// `fixed_bits` enumerates the upper-end flags of the axes other than `axis`
/// in ascending axis order, exactly as returned by [`local_edge_fixed_bits`].
/// Finite elements use this to number edge-owned DoFs in the same
/// `GeometryInfo` line order as
/// [`Triangulation::cell_edges`](crate::grid::Triangulation::cell_edges).
pub const fn local_edge_from_axis_fixed<const DIM: usize>(axis: usize, fixed_bits: usize) -> usize {
    if DIM == 2 {
        // Lines are `2 * normal_axis + side`; the normal is the other axis.
        return 2 * (1 - axis) + fixed_bits;
    }
    if DIM == 3 {
        return match axis {
            // In-plane lines of the z = 0 and z = 1 planes, in 2D order.
            0 => 4 * (fixed_bits >> 1) + 2 + (fixed_bits & 1),
            1 => 4 * (fixed_bits >> 1) + (fixed_bits & 1),
            // Vertical lines join the two z planes above the 2D vertex.
            _ => 8 + fixed_bits,
        };
    }
    // 1D and dimensions where GeometryInfo defines no line table: the
    // tensor-product classification `axis * 2^(DIM-1) + fixed`.
    axis * (1usize << (DIM - 1)) + fixed_bits
}

/// Canonical local vertices of edge `edge` as `[lower, upper]` along its axis.
pub fn local_edge_vertices<const DIM: usize>(edge: usize) -> [usize; 2] {
    let axis = local_edge_axis::<DIM>(edge);
    let fixed = local_edge_fixed_bits::<DIM>(edge);
    let mut lower = [false; DIM];
    let mut bit = 0;
    let mut other = 0;
    while other < DIM {
        if other != axis {
            lower[other] = (fixed >> bit) & 1 == 1;
            bit += 1;
        }
        other += 1;
    }
    let mut upper = lower;
    upper[axis] = true;
    [
        local_vertex_from_upper::<DIM>(lower),
        local_vertex_from_upper::<DIM>(upper),
    ]
}

/// Canonical local vertices of face `local_face`, ascending.
///
/// Ascending vertex order is also `GeometryInfo`'s face-local vertex order:
/// the lowest tangential axis varies fastest.
pub fn local_face_vertices<const DIM: usize>(local_face: usize) -> Vec<usize> {
    let (axis, side) = local_face_axis_side::<DIM>(local_face);
    (0..(1usize << DIM))
        .filter(|&local| local_vertex_upper::<DIM>(local)[axis] == (side == 1))
        .collect()
}

/// Canonical local vertices of face `local_face` in oriented order.
///
/// In 2D a face is a line and the order is `GeometryInfo`'s line direction:
/// `[lower, upper]` along the free axis. In 3D the order is the
/// counter-clockwise cycle seen from outside the cell, i.e. its normal points
/// away from the cell interior. For `DIM > 3` the plain ascending order is
/// returned because no face cycle is defined there.
pub fn local_face_vertex_cycle<const DIM: usize>(local_face: usize) -> Vec<usize> {
    if DIM == 1 {
        return local_face_vertices::<DIM>(local_face);
    }
    if DIM == 2 {
        return local_edge_vertices::<DIM>(local_face).to_vec();
    }
    if DIM > 3 {
        return local_face_vertices::<DIM>(local_face);
    }
    let (axis, side) = local_face_axis_side::<DIM>(local_face);
    // Right-handed tangential pair `u x v = +axis` so that a counter-clockwise
    // cycle in `(u, v)` has normal `+axis` and the reversed cycle `-axis`.
    let u = (axis + 1) % DIM;
    let v = (axis + 2) % DIM;
    let corners = if side == 1 {
        [(false, false), (true, false), (true, true), (false, true)]
    } else {
        [(false, false), (false, true), (true, true), (true, false)]
    };
    corners
        .iter()
        .map(|&(u0, u1)| {
            let mut upper = [false; DIM];
            upper[u] = u0;
            upper[v] = u1;
            upper[axis] = side == 1;
            local_vertex_from_upper::<DIM>(upper)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_dimensional_vertex_order_is_lexicographic() {
        let expected = [(false, false), (true, false), (false, true), (true, true)];
        for (local, &(x, y)) in expected.iter().enumerate() {
            let upper = local_vertex_upper::<2>(local);
            assert_eq!((upper[0], upper[1]), (x, y), "local vertex {local}");
            assert_eq!(local_vertex_from_upper::<2>(upper), local);
            assert_eq!(local_vertex_to_storage::<2>(local), local);
            assert_eq!(storage_vertex_to_local::<2>(local), local);
        }
    }

    #[test]
    fn three_dimensional_vertex_order_extends_lexicographically() {
        for local in 0..8 {
            let upper = local_vertex_upper::<3>(local);
            assert_eq!(local_vertex_from_upper::<3>(upper), local);
            assert_eq!(local_vertex_to_storage::<3>(local), local);
            assert_eq!(storage_vertex_to_local::<3>(local), local);
        }
        assert_eq!(local_vertex_upper::<3>(2), [false, true, false]);
        assert_eq!(local_vertex_upper::<3>(6), [false, true, true]);
    }

    #[test]
    fn two_dimensional_faces_follow_geometry_info_lines() {
        // GeometryInfo<2>::line_to_cell_vertices = {{0, 2}, {1, 3}, {0, 1}, {2, 3}}.
        let expected = [
            (0, 0, [0, 2]),
            (0, 1, [1, 3]),
            (1, 0, [0, 1]),
            (1, 1, [2, 3]),
        ];
        for (local_face, &(axis, side, vertices)) in expected.iter().enumerate() {
            assert_eq!(local_face_axis_side::<2>(local_face), (axis, side));
            assert_eq!(local_face_storage_index::<2>(local_face), 2 * axis + side);
            assert_eq!(local_edge_vertices::<2>(local_face), vertices);
            assert_eq!(local_face_vertex_cycle::<2>(local_face), vertices);
            let mut ascending = local_face_vertices::<2>(local_face);
            ascending.sort_unstable();
            assert_eq!(ascending, vertices);
        }
    }

    #[test]
    fn three_dimensional_face_cycles_point_outward() {
        for face in 0..6 {
            let (axis, side) = local_face_axis_side::<3>(face);
            assert_eq!(face, 2 * axis + side);
            let cycle = local_face_vertex_cycle::<3>(face);
            assert_eq!(cycle.len(), 4);
            let mut sorted = cycle.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, local_face_vertices::<3>(face));
            let coordinates = |local: usize| local_vertex_upper::<3>(local);
            let a = coordinates(cycle[0]);
            let b = coordinates(cycle[1]);
            let c = coordinates(cycle[2]);
            let e1 = [
                b[0] as i32 - a[0] as i32,
                b[1] as i32 - a[1] as i32,
                b[2] as i32 - a[2] as i32,
            ];
            let e2 = [
                c[0] as i32 - b[0] as i32,
                c[1] as i32 - b[1] as i32,
                c[2] as i32 - b[2] as i32,
            ];
            let normal = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let expected = if side == 1 { 1 } else { -1 };
            assert_eq!(normal[axis], expected, "face {face} normal");
            for (other, &component) in normal.iter().enumerate() {
                if other != axis {
                    assert_eq!(component, 0, "face {face} tangential component");
                }
            }
        }
    }

    #[test]
    fn edge_axis_fixed_round_trips_the_geometry_info_line_table() {
        for edge in 0..4 {
            assert_eq!(
                local_edge_from_axis_fixed::<2>(
                    local_edge_axis::<2>(edge),
                    local_edge_fixed_bits::<2>(edge),
                ),
                edge,
                "2D edge {edge}"
            );
        }
        for edge in 0..12 {
            assert_eq!(
                local_edge_from_axis_fixed::<3>(
                    local_edge_axis::<3>(edge),
                    local_edge_fixed_bits::<3>(edge),
                ),
                edge,
                "3D edge {edge}"
            );
        }
    }

    #[test]
    fn three_dimensional_lines_follow_geometry_info() {
        // GeometryInfo<3>::line_to_cell_vertices.
        let expected = [
            [0, 2],
            [1, 3],
            [0, 1],
            [2, 3],
            [4, 6],
            [5, 7],
            [4, 5],
            [6, 7],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ];
        for (edge, &vertices) in expected.iter().enumerate() {
            assert_eq!(local_edge_vertices::<3>(edge), vertices, "edge {edge}");
            let [lower, upper] = vertices;
            let lower_upper = local_vertex_upper::<3>(lower);
            let upper_upper = local_vertex_upper::<3>(upper);
            let axis = local_edge_axis::<3>(edge);
            assert!(!lower_upper[axis], "edge {edge} lower endpoint");
            assert!(upper_upper[axis], "edge {edge} upper endpoint");
            for other in 0..3 {
                if other != axis {
                    assert_eq!(
                        lower_upper[other], upper_upper[other],
                        "edge {edge} fixed axis {other}"
                    );
                }
            }
        }
    }
}
