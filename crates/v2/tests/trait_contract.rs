//! Compile-time contract for the five core traits owned by `dealii-rust-v2`.
//!
//! Every impl in this file is for a type defined here: no v1 type, no v1 path
//! and no dependency outside the crate. `Scalar` is deliberately not
//! implemented for a local type: its private `Sealed` supertrait in
//! `base/scalar.rs` keeps the supported set at `f64` and `f32`.

use std::marker::PhantomData;

use dealii_rust_v2::base::{Point, Scalar, Tensor1};
use dealii_rust_v2::fe::{DofTopology, FiniteElement, MappingKind};
use dealii_rust_v2::grid::{CellGeometry, FaceGeometry, Triangulation};
use dealii_rust_v2::lac::VectorSpace;
use dealii_rust_v2::mapping::{Mapping, MappingQ1};
use dealii_rust_v2::{Error, Result};

fn vertex_count<const DIM: usize>() -> usize {
    1usize
        .checked_shl(u32::try_from(DIM).unwrap_or(u32::MAX))
        .unwrap_or(0)
}

/// Crate-local, dimension-generic dummy mesh with `SPACEDIM >= DIM` and scalar
/// `T` carried only by `PhantomData`. It is a single conforming hypercube cell.
struct ContractMesh<const DIM: usize, const SPACEDIM: usize, T> {
    scalar: PhantomData<fn() -> T>,
}

impl<const DIM: usize, const SPACEDIM: usize, T> ContractMesh<DIM, SPACEDIM, T> {
    fn new() -> Self {
        Self {
            scalar: PhantomData,
        }
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T: Scalar> Triangulation<DIM, SPACEDIM, T>
    for ContractMesh<DIM, SPACEDIM, T>
{
    fn n_active_cells(&self) -> usize {
        1
    }

    fn n_vertices(&self) -> usize {
        vertex_count::<DIM>()
    }

    fn vertex(&self, id: usize) -> Result<Point<SPACEDIM, T>> {
        if id >= self.n_vertices() {
            return Err(Error("contract mesh vertex out of bounds".to_string()));
        }
        let mut coords = [T::zero(); SPACEDIM];
        if id == 1 {
            if let Some(first) = coords.first_mut() {
                *first = T::one();
            }
        }
        Point::new(coords)
    }

    fn cell_geometry(&self, cell: usize) -> Result<CellGeometry<DIM, SPACEDIM, T>> {
        if cell != 0 {
            return Err(Error("contract mesh cell out of bounds".to_string()));
        }
        let n = self.n_vertices();
        if n == 0 {
            return Err(Error(
                "contract mesh dimension exceeds usize range".to_string(),
            ));
        }
        let vertex_ids: Vec<usize> = (0..n).collect();
        let vertices = vertex_ids
            .iter()
            .copied()
            .map(|id| self.vertex(id))
            .collect::<Result<Vec<_>>>()?;
        Ok(CellGeometry {
            cell_index: cell,
            vertex_ids,
            vertices,
        })
    }

    fn cell_edges(&self, cell: usize) -> Result<Vec<[usize; 2]>> {
        if cell != 0 {
            return Err(Error("contract mesh cell out of bounds".to_string()));
        }
        let n = self.n_vertices();
        if n == 0 {
            return Err(Error(
                "contract mesh dimension exceeds usize range".to_string(),
            ));
        }
        let mut edges = Vec::new();
        for axis in 0..DIM {
            let bit = 1usize << axis;
            for mask in 0..n {
                if mask & bit == 0 {
                    edges.push([mask, mask | bit]);
                }
            }
        }
        Ok(edges)
    }

    fn cell_faces(&self, cell: usize) -> Result<Vec<FaceGeometry<DIM, SPACEDIM, T>>> {
        if cell != 0 {
            return Err(Error("contract mesh cell out of bounds".to_string()));
        }
        let n = self.n_vertices();
        if n == 0 {
            return Err(Error(
                "contract mesh dimension exceeds usize range".to_string(),
            ));
        }
        let mut faces = Vec::new();
        for axis in 0..DIM {
            let bit = 1usize << axis;
            for side in 0..2 {
                let vertex_ids = (0..n).filter(|id| id & bit == side * bit).collect();
                faces.push(FaceGeometry::new(faces.len(), vertex_ids, true));
            }
        }
        Ok(faces)
    }

    fn boundary_faces(&self) -> Vec<(usize, FaceGeometry<DIM, SPACEDIM, T>)> {
        self.cell_faces(0)
            .map(|faces| faces.into_iter().map(|face| (0, face)).collect())
            .unwrap_or_default()
    }
}

/// Crate-local vector proving `VectorSpace<T>` needs no v1 matrix or vector.
#[derive(Clone)]
struct ContractVector<T>(Vec<T>);

impl<T: Scalar> VectorSpace<T> for ContractVector<T> {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn dot(&self, other: &Self) -> T {
        assert_eq!(self.len(), other.len(), "contract vector length mismatch");
        self.0
            .iter()
            .zip(other.0.iter())
            .fold(T::zero(), |sum, (&a, &b)| sum + a * b)
    }

    fn axpy(&mut self, alpha: T, x: &Self) {
        assert_eq!(self.len(), x.len(), "contract vector length mismatch");
        for (dst, &src) in self.0.iter_mut().zip(x.0.iter()) {
            *dst += alpha * src;
        }
    }

    fn scale(&mut self, alpha: T) {
        for value in &mut self.0 {
            *value *= alpha;
        }
    }

    fn assign_zero(&mut self) {
        self.0.fill(T::zero());
    }

    fn zero_like(&self) -> Self {
        Self(vec![T::zero(); self.len()])
    }

    fn is_finite(&self) -> bool {
        self.0.iter().all(|&value| T::is_finite(value))
    }
}

/// Crate-local finite element proving `FiniteElement<DIM, T>` is dimension- and
/// scalar-generic without any v1 element type.
struct ContractElement<const DIM: usize, T> {
    support_points: Vec<Point<DIM, T>>,
    scalar: PhantomData<fn() -> T>,
}

impl<const DIM: usize, T: Scalar> ContractElement<DIM, T> {
    fn new() -> Self {
        let support_points = (0..vertex_count::<DIM>())
            .map(|_| Point::origin())
            .collect();
        Self {
            support_points,
            scalar: PhantomData,
        }
    }
}

impl<const DIM: usize, T: Scalar> FiniteElement<DIM, T> for ContractElement<DIM, T> {
    fn topology(&self) -> DofTopology {
        DofTopology {
            per_vertex: 1,
            ..DofTopology::default()
        }
    }

    fn n_dofs_per_cell(&self) -> usize {
        self.support_points.len()
    }

    fn n_components(&self) -> usize {
        1
    }

    fn mapping_kind(&self) -> MappingKind {
        MappingKind::Lagrange
    }

    fn component_of_dof(&self, _i: usize) -> usize {
        0
    }

    fn support_points(&self) -> &[Point<DIM, T>] {
        &self.support_points
    }

    fn is_continuous(&self) -> bool {
        true
    }

    fn shape_value(&self, i: usize, comp: usize, _xi: Point<DIM, T>) -> T {
        if comp == 0 && i < self.n_dofs_per_cell() {
            T::one()
        } else {
            T::zero()
        }
    }

    fn shape_grad(&self, _i: usize, _comp: usize, _xi: Point<DIM, T>) -> Tensor1<DIM, T> {
        Tensor1::zero()
    }
}

// Each helper is instantiated below, so the trait bounds are checked at
// compile time rather than only when a method happens to be called.
fn assert_scalar<T: Scalar>() {}
fn assert_vector<T: Scalar, V: VectorSpace<T>>() {}
fn assert_triangulation<const D: usize, const S: usize, T: Scalar, M: Triangulation<D, S, T>>() {}
fn assert_mapping<const D: usize, const S: usize, T: Scalar, M: Mapping<D, S, T>>() {}
fn assert_fe<const D: usize, T: Scalar, F: FiniteElement<D, T>>() {}

#[test]
fn five_core_traits_are_usable_with_crate_local_types() {
    assert_scalar::<f64>();
    assert_scalar::<f32>();
    assert_vector::<f64, ContractVector<f64>>();
    assert_vector::<f32, ContractVector<f32>>();
    assert_triangulation::<2, 3, f64, ContractMesh<2, 3, f64>>();
    assert_triangulation::<3, 3, f32, ContractMesh<3, 3, f32>>();
    assert_mapping::<2, 3, f64, MappingQ1<2, 3, f64>>();
    assert_mapping::<1, 1, f32, MappingQ1<1, 1, f32>>();
    assert_fe::<2, f64, ContractElement<2, f64>>();
    assert_fe::<3, f32, ContractElement<3, f32>>();

    let mesh = ContractMesh::<2, 3, f64>::new();
    let cell = mesh.cell_geometry(0).unwrap();
    assert_eq!(mesh.n_active_cells(), 1);
    assert_eq!(mesh.n_vertices(), 4);
    assert_eq!(cell.vertices.len(), 4);
    assert_eq!(mesh.cell_edges(0).unwrap().len(), 4);
    assert_eq!(mesh.cell_faces(0).unwrap().len(), 4);
    assert_eq!(mesh.boundary_faces().len(), 4);
    assert!(mesh.vertex(4).is_err());

    let mapping = MappingQ1::<2, 3, f64>::new();
    let mapped = mapping
        .transform_unit_to_real(&cell, Point::origin())
        .unwrap();
    assert!(mapped.coords().iter().all(|value| value.is_finite()));

    let mut vector = ContractVector(vec![1.0, 2.0]);
    assert_eq!(vector.dot(&vector), 5.0);
    vector.axpy(2.0, &ContractVector(vec![1.0, 1.0]));
    assert_eq!(vector.0, vec![3.0, 4.0]);
    assert!(vector.is_finite());

    let element = ContractElement::<2, f64>::new();
    assert_eq!(element.n_dofs_per_cell(), 4);
    assert_eq!(element.support_points().len(), 4);
    assert_eq!(element.shape_value(0, 0, Point::origin()), 1.0);
    assert_eq!(f64::zero(), 0.0);
    assert!(f32::epsilon() > 0.0);
}
