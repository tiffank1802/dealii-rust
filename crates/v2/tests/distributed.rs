//! Distributed-memory layer of the standalone v2 crate: cell partitioning,
//! ghost layers, ghost exchanges, and distributed vectors, simulated on 1, 2,
//! and 4 in-memory ranks.

use std::collections::BTreeSet;

use dealii_rust_v2::base::Point;
use dealii_rust_v2::distributed::{
    CellPartition, Communicator, DistributedTriangulation, DistributedVector, MemoryWorld,
    VectorLayout,
};
use dealii_rust_v2::grid::{CellId, FlatTriangulation};
use dealii_rust_v2::lac::VectorSpace;

const RANKS: [usize; 3] = [1, 2, 4];

fn assert_close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-12, "{actual} != {expected}");
}

/// Structured `n x n` quad mesh of `[0, n]^2`.
fn quad_grid(n: usize) -> FlatTriangulation<2, 2> {
    let mut vertices = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            vertices.push(Point([i as f64, j as f64]));
        }
    }
    let stride = n + 1;
    let mut cells = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let v = j * stride + i;
            cells.push(vec![v, v + 1, v + stride, v + stride + 1]);
        }
    }
    FlatTriangulation::new(vertices, cells).expect("structured quad grid")
}

#[test]
fn partition_covers_every_cell_once_and_is_balanced() {
    let tria = quad_grid(4);
    let n_cells = tria.n_active_cells();
    assert_eq!(n_cells, 16);
    for n_ranks in RANKS {
        let partition = CellPartition::from_triangulation(&tria, n_ranks).unwrap();
        assert_eq!(partition.n_cells(), n_cells);
        assert_eq!(partition.n_ranks(), n_ranks);

        let mut coverage = vec![0usize; n_cells];
        let mut sizes = Vec::new();
        for rank in 0..n_ranks {
            let cells = partition.rank_cells(rank).unwrap();
            sizes.push(cells.len());
            for &active in cells {
                coverage[active] += 1;
            }
            let range = partition.rank_range(rank).unwrap();
            assert_eq!(range.len(), cells.len());
            for (offset, &active) in cells.iter().enumerate() {
                assert_eq!(partition.global_id(active).unwrap(), range.start + offset);
                assert_eq!(partition.owner_of(active).unwrap(), rank);
            }
        }
        assert!(
            coverage.iter().all(|&count| count == 1),
            "every cell must be owned exactly once"
        );
        assert_eq!(sizes.iter().sum::<usize>(), n_cells);
        let min = *sizes.iter().min().unwrap();
        let max = *sizes.iter().max().unwrap();
        assert!(max - min <= 1, "unbalanced partition: {sizes:?}");

        // The partition is a pure function of the mesh and rank count.
        let again = CellPartition::from_triangulation(&tria, n_ranks).unwrap();
        assert_eq!(partition, again);
    }
}

#[test]
fn partition_tie_break_uses_ascending_active_index() {
    // Two overlapping unit squares with separate vertices: both centres are
    // exactly (0.5, 0.5), so their Morton keys are identical.
    let vertices = vec![
        Point([0.0, 0.0]),
        Point([1.0, 0.0]),
        Point([0.0, 1.0]),
        Point([1.0, 1.0]),
        Point([0.0, 0.0]),
        Point([1.0, 0.0]),
        Point([0.0, 1.0]),
        Point([1.0, 1.0]),
    ];
    let cells = vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]];
    let tria: FlatTriangulation<2, 2> =
        FlatTriangulation::new(vertices, cells).expect("overlapping squares");
    let partition = CellPartition::from_triangulation(&tria, 2).unwrap();
    assert_eq!(partition.active_index(0).unwrap(), 0);
    assert_eq!(partition.active_index(1).unwrap(), 1);
    assert_eq!(partition.rank_cells(0).unwrap(), &[0]);
    assert_eq!(partition.rank_cells(1).unwrap(), &[1]);
}

#[test]
fn ghost_layer_is_exactly_the_off_rank_face_neighbours() {
    let tria = quad_grid(4);
    for n_ranks in RANKS {
        let partition = CellPartition::from_triangulation(&tria, n_ranks).unwrap();
        let world = MemoryWorld::new(n_ranks).unwrap();
        for rank in 0..n_ranks {
            let comm = world.communicator(rank).unwrap();
            let view = DistributedTriangulation::new(&tria, comm, partition.clone()).unwrap();
            assert_eq!(view.n_owned(), partition.rank_range(rank).unwrap().len());
            assert_eq!(view.n_ranks(), n_ranks);
            assert_eq!(view.rank(), rank);

            let owned: BTreeSet<usize> = view.owned_cells().iter().copied().collect();
            let mut expected = BTreeSet::new();
            for &active in &owned {
                let id = CellId::from_index(active);
                for local_face in 0..4 {
                    for neighbour in tria.cell_neighbor_ids(id, local_face).unwrap() {
                        if !owned.contains(&neighbour.index()) {
                            expected.insert(neighbour.index());
                        }
                    }
                }
            }
            assert_eq!(
                view.ghost_cells(),
                expected.iter().copied().collect::<Vec<_>>()
            );

            for &ghost in view.ghost_cells() {
                assert!(!owned.contains(&ghost));
                assert!(view.is_ghost(ghost).unwrap());
                assert!(!view.is_owned(ghost).unwrap());
                let owner = view.owner_of(ghost).unwrap();
                assert_eq!(owner, partition.owner_of(ghost).unwrap());
                assert_ne!(owner, rank);
            }
            for &active in &owned {
                assert!(view.is_owned(active).unwrap());
                assert!(!view.is_ghost(active).unwrap());
                assert_eq!(view.owner_of(active).unwrap(), rank);
            }

            assert_eq!(view.n_local(), view.n_owned() + view.n_ghosts());
            for (local, &active) in view
                .owned_cells()
                .iter()
                .chain(view.ghost_cells())
                .enumerate()
            {
                assert_eq!(view.local_index(active), Some(local));
                assert_eq!(
                    view.local_global_id(local),
                    Some(partition.global_id(active).unwrap())
                );
            }
            assert_eq!(view.local_index(tria.n_active_cells()), None);
        }
    }
}

#[test]
fn ghost_exchange_propagates_owned_values_to_all_ranks() {
    let tria = quad_grid(4);
    for n_ranks in RANKS {
        let partition = CellPartition::from_triangulation(&tria, n_ranks).unwrap();
        let world = MemoryWorld::new(n_ranks).unwrap();
        let results = world.run(|rank, comm| {
            let view =
                DistributedTriangulation::new(&tria, comm.clone(), partition.clone()).unwrap();
            let owned_values: Vec<f64> = view
                .owned_cells()
                .iter()
                .map(|&active| partition.global_id(active).unwrap() as f64 * 10.0 + 1.0)
                .collect();
            let ghost_values = view.ghost_exchange(&owned_values).unwrap();
            let expected: Vec<f64> = view
                .ghost_cells()
                .iter()
                .map(|&active| partition.global_id(active).unwrap() as f64 * 10.0 + 1.0)
                .collect();
            assert_eq!(ghost_values, expected);
            (rank, ghost_values.len())
        });
        for (rank, ghosts) in results {
            let comm = world.communicator(rank).unwrap();
            let view = DistributedTriangulation::new(&tria, comm, partition.clone()).unwrap();
            assert_eq!(ghosts, view.n_ghosts());
        }
    }
}

#[test]
fn distributed_dot_and_norm_match_the_serial_assembled_vectors() {
    let tria = quad_grid(4);
    let n_global = tria.n_active_cells();
    for n_ranks in RANKS {
        let partition = CellPartition::from_triangulation(&tria, n_ranks).unwrap();
        let world = MemoryWorld::new(n_ranks).unwrap();
        let pieces = world.run(|rank, comm| {
            let layout = VectorLayout::from_partition(&partition, rank).unwrap();
            let mut x = DistributedVector::<_, f64>::new(comm.clone(), layout.clone());
            let mut y = DistributedVector::<_, f64>::new(comm.clone(), layout.clone());
            let start = layout.owned_range().start;
            for (offset, slot) in x.owned_mut().iter_mut().enumerate() {
                *slot = (start + offset) as f64 + 1.0;
            }
            for (offset, slot) in y.owned_mut().iter_mut().enumerate() {
                *slot = 2.0 * (start + offset) as f64 + 3.0;
            }
            let dot = x.dot(&y);
            let norm = x.norm();
            (
                layout.owned_range(),
                x.owned().to_vec(),
                y.owned().to_vec(),
                dot,
                norm,
            )
        });

        let mut assembled_x = vec![0.0; n_global];
        let mut assembled_y = vec![0.0; n_global];
        for (range, x_values, y_values, _, _) in &pieces {
            for (offset, &value) in x_values.iter().enumerate() {
                assembled_x[range.start + offset] = value;
            }
            for (offset, &value) in y_values.iter().enumerate() {
                assembled_y[range.start + offset] = value;
            }
        }
        assert!(assembled_x.iter().all(|&value| value != 0.0));
        assert!(assembled_y.iter().all(|&value| value != 0.0));
        let serial_dot: f64 = assembled_x
            .iter()
            .zip(assembled_y.iter())
            .map(|(&x, &y)| x * y)
            .sum();
        let serial_norm: f64 = assembled_x.iter().map(|&x| x * x).sum::<f64>().sqrt();
        for (_, _, _, dot, norm) in pieces {
            assert_close(dot, serial_dot);
            assert_close(norm, serial_norm);
        }
    }
}

#[test]
fn vector_compress_and_set_ghost_keep_values_consistent() {
    let tria = quad_grid(4);
    for n_ranks in RANKS {
        let partition = CellPartition::from_triangulation(&tria, n_ranks).unwrap();
        let world = MemoryWorld::new(n_ranks).unwrap();
        let results = world.run(|rank, comm| {
            let view =
                DistributedTriangulation::new(&tria, comm.clone(), partition.clone()).unwrap();
            let layout = view.vector_layout().unwrap();
            assert_eq!(layout.owned_range(), partition.rank_range(rank).unwrap());
            assert_eq!(layout.n_global(), tria.n_active_cells());
            for &ghost in layout.ghost_indices() {
                assert!(!layout.owned_range().contains(&ghost));
            }
            let mut vector = DistributedVector::<_, f64>::new(comm.clone(), layout.clone());
            let start = layout.owned_range().start;
            for (offset, slot) in vector.owned_mut().iter_mut().enumerate() {
                *slot = (start + offset) as f64 + 0.5;
            }
            vector.compress().unwrap();
            for &ghost in layout.ghost_indices() {
                assert_eq!(vector.ghost_value(ghost).unwrap(), ghost as f64 + 0.5);
            }
            if let Some(&ghost) = layout.ghost_indices().first() {
                vector.set_ghost(ghost, 42.0).unwrap();
                assert_eq!(vector.ghost_value(ghost).unwrap(), 42.0);
                let local = layout.owned_len()
                    + layout
                        .ghost_indices()
                        .binary_search(&ghost)
                        .expect("ghost is in the layout");
                assert_eq!(vector.local_element(local).unwrap(), 42.0);
            }
            (rank, layout.ghost_indices().len())
        });
        for (rank, ghosts) in results {
            let comm = world.communicator(rank).unwrap();
            let view = DistributedTriangulation::new(&tria, comm, partition.clone()).unwrap();
            assert_eq!(ghosts, view.vector_layout().unwrap().ghost_indices().len());
        }
    }
}

#[test]
fn axpy_updates_owned_and_ghost_entries() {
    let tria = quad_grid(4);
    for n_ranks in RANKS {
        let partition = CellPartition::from_triangulation(&tria, n_ranks).unwrap();
        let world = MemoryWorld::new(n_ranks).unwrap();
        let results = world.run(|rank, comm| {
            let view =
                DistributedTriangulation::new(&tria, comm.clone(), partition.clone()).unwrap();
            let layout = view.vector_layout().unwrap();
            let mut x = DistributedVector::<_, f64>::new(comm.clone(), layout.clone());
            let mut y = DistributedVector::<_, f64>::new(comm.clone(), layout.clone());
            let start = layout.owned_range().start;
            for (offset, slot) in x.owned_mut().iter_mut().enumerate() {
                *slot = (start + offset) as f64;
            }
            y.owned_mut().fill(1.0);
            x.compress().unwrap();
            y.compress().unwrap();
            y.axpy(2.0, &x);
            for local in 0..y.local_len() {
                let global = layout.local_global_index(local).unwrap();
                assert_eq!(y.local_element(local).unwrap(), 1.0 + 2.0 * global as f64);
            }
            (rank, y.owned_range(), y.owned().to_vec())
        });
        for (rank, range, values) in results {
            assert_eq!(range, partition.rank_range(rank).unwrap());
            for (offset, value) in values.iter().enumerate() {
                assert_eq!(*value, 1.0 + 2.0 * (range.start + offset) as f64);
            }
        }
    }
}

#[test]
fn single_cell_mesh_on_four_ranks_leaves_ranks_empty() {
    let tria = quad_grid(1);
    let partition = CellPartition::from_triangulation(&tria, 4).unwrap();
    let counts: Vec<usize> = (0..4)
        .map(|rank| partition.rank_cells(rank).unwrap().len())
        .collect();
    assert_eq!(counts, vec![1, 0, 0, 0]);
    assert_eq!(partition.offsets(), &[0, 1, 1, 1, 1]);

    let world = MemoryWorld::new(4).unwrap();
    let results = world.run(|rank, comm| {
        let view = DistributedTriangulation::new(&tria, comm.clone(), partition.clone()).unwrap();
        assert_eq!(view.n_owned(), usize::from(rank == 0));
        assert_eq!(view.n_ghosts(), 0);
        let layout = view.vector_layout().unwrap();
        let mut vector = DistributedVector::<_, f64>::new(comm.clone(), layout);
        if let Some(slot) = vector.owned_mut().first_mut() {
            *slot = 3.0;
        }
        vector.compress().unwrap();
        let dot = vector.dot(&vector);
        (rank, view.n_owned(), view.n_ghosts(), dot)
    });
    for (rank, owned, ghosts, dot) in results {
        assert_eq!(owned, usize::from(rank == 0));
        assert_eq!(ghosts, 0);
        assert_eq!(dot, 9.0);
    }
}

#[test]
fn serial_communicator_collectives_are_identities() {
    let world = MemoryWorld::new(1).unwrap();
    let comm = world.communicator(0).unwrap();
    assert_eq!(comm.rank(), 0);
    assert_eq!(comm.size(), 1);
    assert_eq!(comm.sum(2.5), 2.5);
    assert_eq!(comm.all_gather(&[1.0, 2.0]), vec![vec![1.0, 2.0]]);
    comm.barrier();
}

#[test]
fn memory_communicator_reduces_in_rank_order() {
    let world = MemoryWorld::new(4).unwrap();
    let sums = world.run(|rank, comm| comm.sum(rank as f64));
    assert_eq!(sums, vec![6.0; 4]);
    let gathered = world.run(|rank, comm| comm.all_gather(&[rank as f64, 10.0]));
    assert_eq!(
        gathered,
        vec![
            vec![
                vec![0.0, 10.0],
                vec![1.0, 10.0],
                vec![2.0, 10.0],
                vec![3.0, 10.0]
            ];
            4
        ]
    );
    world.run(|_, comm| comm.barrier());
}

#[test]
fn invalid_ranks_indices_and_layouts_are_rejected() {
    assert!(MemoryWorld::new(0).is_err());
    let world = MemoryWorld::new(2).unwrap();
    assert!(world.communicator(2).is_err());

    let tria = quad_grid(2);
    assert!(CellPartition::from_triangulation(&tria, 0).is_err());
    let partition = CellPartition::from_triangulation(&tria, 2).unwrap();
    assert!(partition.rank_cells(2).is_err());
    assert!(partition.rank_range(2).is_err());
    assert!(partition.owner_of(tria.n_active_cells()).is_err());
    assert!(partition.global_id(tria.n_active_cells()).is_err());
    assert!(partition.active_index(tria.n_active_cells()).is_err());

    let comm = world.communicator(0).unwrap();
    let view = DistributedTriangulation::new(&tria, comm.clone(), partition.clone()).unwrap();
    assert!(view.owner_of(tria.n_active_cells()).is_err());
    assert!(view.is_owned(tria.n_active_cells()).is_err());
    assert!(view.is_ghost(tria.n_active_cells()).is_err());

    // A partition of another mesh and a communicator of another size are
    // both rejected.
    let other = quad_grid(3);
    let other_partition = CellPartition::from_triangulation(&other, 2).unwrap();
    assert!(DistributedTriangulation::new(&tria, comm.clone(), other_partition).is_err());
    let world4 = MemoryWorld::new(4).unwrap();
    let comm4 = world4.communicator(0).unwrap();
    assert!(DistributedTriangulation::new(&tria, comm4, partition.clone()).is_err());

    let layout = VectorLayout::from_partition(&partition, 0).unwrap();
    let mut vector = DistributedVector::<_, f64>::new(comm, layout);
    let len = vector.local_len();
    assert!(vector.local_element(len).is_err());
    assert!(vector.local_element_mut(len).is_err());
    assert!(vector.set_ghost(0, 1.0).is_err());
    assert!(vector.ghost_value(0).is_err());

    assert!(VectorLayout::new(4, 0..2, vec![1], vec![0, 2, 4]).is_err());
    assert!(VectorLayout::new(4, 1..3, vec![], vec![0, 2, 4]).is_err());
    assert!(VectorLayout::new(4, 0..2, vec![3, 3], vec![0, 2, 4]).is_err());
    assert!(VectorLayout::new(4, 0..2, vec![], vec![0, 2, 3]).is_err());
    assert!(VectorLayout::new(4, 0..2, vec![], vec![2, 2, 4]).is_err());
    assert!(VectorLayout::new(4, 0..2, vec![4], vec![0, 2, 4]).is_err());
}
