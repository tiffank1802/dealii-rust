#![forbid(unsafe_code)]

use crate::lac::CooBuilder;
use crate::v2::base::{Point, Scalar};
use crate::v2::fe::FiniteElement;
use crate::v2::grid::Triangulation;
use crate::v2::mapping::Mapping;
use crate::v2::parallel::par_map_indexed;
use crate::{Result, error};
use std::collections::{BTreeSet, HashMap};

/// Conservative upper bound strictly within `i64::MIN..=i64::MAX` so scaled
/// coordinates never saturate when cast to `i64`.
const QUANTIZE_MAX_ABS: f64 = 9.0e18;

/// Tolerance used to test whether a reference support point lies on `[0, 1]^DIM`
/// and on a specific reference face.
const FACE_TOL: f64 = 1e-12;

/// Result of the parallel support-point pass for one local DoF.
///
/// The serial dedup pass consumes these in cell/local index order, so global
/// DoF numbers and their support points keep the frozen first-seen order.
struct PreparedSupport<const SPACEDIM: usize, T: Scalar> {
    point: Point<SPACEDIM, T>,
    continuous_key: Option<(usize, usize, [i64; SPACEDIM])>,
    component: usize,
    on_boundary: bool,
}

/// Global degree-of-freedom numbering and cell-to-DoF connectivity for a
/// `DIM`-dimensional triangulation and finite element space with scalar `T`
/// (`f64` by default). Support points live in `SPACEDIM` ambient dimensions;
/// boundary detection stays in reference (`DIM`) coordinates.
#[derive(Debug, Clone)]
pub struct DoFHandler<const DIM: usize, const SPACEDIM: usize = DIM, T = f64> {
    n_dofs: usize,
    n_cells: usize,
    n_components: usize,
    dofs_per_cell: usize,
    cell_dofs: Vec<usize>,
    support_points: Vec<Point<SPACEDIM, T>>,
    dof_components: Vec<usize>,
    boundary_dofs: Vec<usize>,
}

/// Quantize a physical coordinate into an integer grid key, rejecting non-finite
/// or out-of-range values before casting. Quantization always happens on `f64`
/// with the scale specific to `T`, so distinct DoFs stay distinct across cells.
fn quantize_coord<T: Scalar>(coord: T) -> Result<i64> {
    let coord = coord.to_f64();
    if !coord.is_finite() {
        return Err(error("DoF support point coordinate must be finite"));
    }
    let scaled = (coord * T::quantize_scale()).round();
    if !scaled.is_finite() || !(-QUANTIZE_MAX_ABS..=QUANTIZE_MAX_ABS).contains(&scaled) {
        return Err(error(
            "DoF support point coordinate out of quantization range",
        ));
    }
    Ok(scaled as i64)
}

/// Quantize all `DIM` coordinates of a physical point into an integer key.
fn quantize_point<const DIM: usize, T: Scalar>(p: Point<DIM, T>) -> Result<[i64; DIM]> {
    let mut key = [0i64; DIM];
    for (slot, &coord) in key.iter_mut().zip(p.0.iter()) {
        *slot = quantize_coord(coord)?;
    }
    Ok(key)
}

/// Return `true` if reference point `xi` lies in `[0, 1]^DIM` (within [`FACE_TOL`])
/// and sits on codimension-1 face `local_face` matching [`Triangulation::cell_faces`].
///
/// `DIM = 2` keeps the frozen deal.II order (`y=0, x=1, y=1, x=0`); every
/// other dimension uses the hypercube pair numbering `axis = local_face / 2`,
/// `target = local_face % 2`, giving exactly `2 * DIM` faces.
fn point_on_reference_face<const DIM: usize, T: Scalar>(
    xi: Point<DIM, T>,
    local_face: usize,
) -> bool {
    let mut coords = [0.0_f64; DIM];
    for (slot, &coord) in coords.iter_mut().zip(xi.0.iter()) {
        *slot = coord.to_f64();
    }
    if coords
        .iter()
        .any(|&c| !c.is_finite() || c < -FACE_TOL || c > 1.0 + FACE_TOL)
    {
        return false;
    }
    if DIM == 2 {
        return match local_face {
            0 => coords[1].abs() <= FACE_TOL,
            1 => (coords[0] - 1.0).abs() <= FACE_TOL,
            2 => (coords[1] - 1.0).abs() <= FACE_TOL,
            3 => coords[0].abs() <= FACE_TOL,
            _ => false,
        };
    }
    if local_face < 2 * DIM {
        let axis = local_face / 2;
        let target = (local_face % 2) as f64;
        return (coords[axis] - target).abs() <= FACE_TOL;
    }
    false
}

impl<const DIM: usize, const SPACEDIM: usize, T: Scalar> DoFHandler<DIM, SPACEDIM, T> {
    /// Distribute global degrees of freedom over `triangulation` for finite element
    /// `fe` mapped by `mapping`.
    pub fn distribute_dofs<TRI, M>(
        triangulation: &TRI,
        fe: &dyn FiniteElement<DIM, T>,
        mapping: &M,
    ) -> Result<Self>
    where
        TRI: Triangulation<DIM, SPACEDIM, T>,
        M: Mapping<DIM, SPACEDIM, T>,
    {
        let n_cells = triangulation.n_active_cells();
        if n_cells == 0 {
            return Err(error("triangulation has no active cells"));
        }
        let dofs_per_cell = fe.n_dofs_per_cell();
        if dofs_per_cell == 0 {
            return Err(error("finite element has no degrees of freedom"));
        }
        let n_components = fe.n_components();
        if n_components == 0 {
            return Err(error("finite element has zero components"));
        }
        let ref_support_points = fe.support_points();
        if ref_support_points.len() != dofs_per_cell {
            return Err(error(
                "finite element support_points length does not match n_dofs_per_cell",
            ));
        }

        let total_local = n_cells
            .checked_mul(dofs_per_cell)
            .ok_or_else(|| error("DoF table size overflow"))?;

        let mut cell_dofs = Vec::with_capacity(total_local);
        let mut support_points = Vec::new();
        let mut dof_components = Vec::new();
        let mut continuous_map: HashMap<(usize, usize, [i64; SPACEDIM]), usize> = HashMap::new();
        let mut boundary_set = BTreeSet::new();

        // First pass: geometry, mapped support points and quantization keys are
        // independent per cell and are collected by cell index. No worker
        // mutates the global DoF tables.
        let prepared = par_map_indexed(n_cells, |cell| {
            let cell_geom = triangulation.cell_geometry(cell)?;
            let faces = triangulation.cell_faces(cell)?;
            ref_support_points
                .iter()
                .enumerate()
                .map(|(local_i, &xi)| {
                    let comp = fe.component_of_dof(local_i);
                    if comp >= n_components {
                        return Err(error("DoF component index out of bounds"));
                    }
                    let point = mapping.transform_unit_to_real(&cell_geom, xi)?;
                    let continuous = fe.is_dof_continuous(local_i);
                    let continuous_key = if continuous {
                        Some((comp, fe.dof_block(local_i), quantize_point(point)?))
                    } else {
                        None
                    };
                    let on_boundary = continuous
                        && faces.iter().any(|face| {
                            face.is_boundary && point_on_reference_face(xi, face.local_face)
                        });
                    Ok(PreparedSupport {
                        point,
                        continuous_key,
                        component: comp,
                        on_boundary,
                    })
                })
                .collect::<Result<Vec<_>>>()
        });

        // Second pass: deduplication stays serial so the first-seen DoF order
        // cannot depend on worker scheduling.
        for cell_result in prepared {
            for entry in cell_result? {
                let global_dof = if let Some(key) = entry.continuous_key {
                    if let Some(&existing) = continuous_map.get(&key) {
                        existing
                    } else {
                        let id = support_points.len();
                        support_points.push(entry.point);
                        dof_components.push(entry.component);
                        continuous_map.insert(key, id);
                        id
                    }
                } else {
                    let id = support_points.len();
                    support_points.push(entry.point);
                    dof_components.push(entry.component);
                    id
                };

                cell_dofs.push(global_dof);
                if entry.on_boundary {
                    boundary_set.insert(global_dof);
                }
            }
        }

        let n_dofs = support_points.len();
        let boundary_dofs = boundary_set.into_iter().collect();

        Ok(Self {
            n_dofs,
            n_cells,
            n_components,
            dofs_per_cell,
            cell_dofs,
            support_points,
            dof_components,
            boundary_dofs,
        })
    }

    /// Total number of global degrees of freedom.
    pub fn n_dofs(&self) -> usize {
        self.n_dofs
    }

    /// Total number of active cells.
    pub fn n_cells(&self) -> usize {
        self.n_cells
    }

    /// Number of solution components in the underlying finite element space.
    pub fn n_components(&self) -> usize {
        self.n_components
    }

    /// Number of local degrees of freedom per cell.
    pub fn dofs_per_cell(&self) -> usize {
        self.dofs_per_cell
    }

    /// Global DoF indices for `cell` in local DoF order.
    pub fn cell_dofs(&self, cell: usize) -> Result<&[usize]> {
        if cell >= self.n_cells {
            return Err(error("cell index out of bounds"));
        }
        let start = cell * self.dofs_per_cell;
        Ok(&self.cell_dofs[start..start + self.dofs_per_cell])
    }

    /// Ambient coordinates of the support point for every global DoF `0..n_dofs()`.
    pub fn dof_support_points(&self) -> &[Point<SPACEDIM, T>] {
        &self.support_points
    }

    /// Primary solution component associated with global degree of freedom `dof`.
    pub fn dof_component(&self, dof: usize) -> Result<usize> {
        self.dof_components
            .get(dof)
            .copied()
            .ok_or_else(|| error("DoF index out of bounds"))
    }

    /// Sorted unique global indices of continuous DoFs lying on domain boundary faces.
    pub fn boundary_dofs(&self) -> &[usize] {
        &self.boundary_dofs
    }

    /// Sorted unique global indices of continuous boundary DoFs belonging to `comp`.
    pub fn boundary_dofs_for_component(&self, comp: usize) -> Vec<usize> {
        self.boundary_dofs
            .iter()
            .copied()
            .filter(|&dof| self.dof_components[dof] == comp)
            .collect()
    }

    /// Create an empty `n_dofs x n_dofs` COO matrix builder sized for this DoF space.
    pub fn new_coo_builder(&self) -> CooBuilder {
        CooBuilder::new(self.n_dofs, self.n_dofs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hex::HexMesh;
    use crate::quad::QuadMesh;
    use crate::v2::base::Tensor1;
    use crate::v2::fe::{DofTopology, FESystem, FeDgq, FeQ, MappingKind};
    use crate::v2::grid::{CellGeometry, FaceGeometry, LineMesh};
    use crate::v2::mapping::MappingQ1;

    struct EmptyTriangulation<const DIM: usize>;

    impl<const DIM: usize> Triangulation<DIM> for EmptyTriangulation<DIM> {
        fn n_active_cells(&self) -> usize {
            0
        }

        fn n_vertices(&self) -> usize {
            0
        }

        fn vertex(&self, _id: usize) -> Result<Point<DIM>> {
            Err(error("empty"))
        }

        fn cell_geometry(&self, _cell: usize) -> Result<CellGeometry<DIM>> {
            Err(error("empty"))
        }

        fn cell_edges(&self, _cell: usize) -> Result<Vec<[usize; 2]>> {
            Err(error("empty"))
        }

        fn cell_faces(&self, _cell: usize) -> Result<Vec<FaceGeometry<DIM>>> {
            Err(error("empty"))
        }

        fn boundary_faces(&self) -> Vec<(usize, FaceGeometry<DIM>)> {
            Vec::new()
        }
    }

    struct ZeroDofFe<const DIM: usize>;

    impl<const DIM: usize> FiniteElement<DIM> for ZeroDofFe<DIM> {
        fn topology(&self) -> DofTopology {
            DofTopology::default()
        }

        fn n_dofs_per_cell(&self) -> usize {
            0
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

        fn support_points(&self) -> &[Point<DIM>] {
            &[]
        }

        fn is_continuous(&self) -> bool {
            true
        }

        fn shape_value(&self, _i: usize, _comp: usize, _xi: Point<DIM>) -> f64 {
            0.0
        }

        fn shape_grad(&self, _i: usize, _comp: usize, _xi: Point<DIM>) -> Tensor1<DIM> {
            Tensor1::zero()
        }
    }

    #[test]
    fn reject_empty_triangulation_and_zero_dof_fe() {
        let empty = EmptyTriangulation::<2>;
        let fe = FeQ::<2>::new(1).unwrap();
        let mapping = MappingQ1::<2>::new();
        assert!(DoFHandler::distribute_dofs(&empty, &fe, &mapping).is_err());

        let mesh = LineMesh::unit_interval(2).unwrap();
        let zero_fe = ZeroDofFe::<1>;
        let mapping_1d = MappingQ1::<1>::new();
        assert!(DoFHandler::distribute_dofs(&mesh, &zero_fe, &mapping_1d).is_err());
    }

    #[test]
    fn distribute_dofs_1d_continuous_and_dg() {
        let mesh = LineMesh::unit_interval(4).unwrap();
        let mapping = MappingQ1::<1>::new();

        let fe_q2 = FeQ::<1>::new(2).unwrap();
        let dh_q2 = DoFHandler::distribute_dofs(&mesh, &fe_q2, &mapping).unwrap();
        assert_eq!(dh_q2.n_dofs(), 9);
        assert_eq!(dh_q2.n_cells(), 4);
        assert_eq!(dh_q2.n_components(), 1);
        assert_eq!(dh_q2.dofs_per_cell(), 3);
        assert_eq!(dh_q2.boundary_dofs().len(), 2);
        for &b in dh_q2.boundary_dofs() {
            let x = dh_q2.dof_support_points()[b].0[0];
            assert!(x.abs() < 1e-12 || (x - 1.0).abs() < 1e-12);
        }
        assert!(dh_q2.cell_dofs(4).is_err());
        assert!(dh_q2.dof_component(9).is_err());

        let fe_dg1 = FeDgq::<1>::new(1).unwrap();
        let dh_dg1 = DoFHandler::distribute_dofs(&mesh, &fe_dg1, &mapping).unwrap();
        assert_eq!(dh_dg1.n_dofs(), 8);
        assert!(dh_dg1.boundary_dofs().is_empty());
    }

    #[test]
    fn distribute_dofs_2d_and_3d_conforming() {
        let quad = QuadMesh::unit_square(2).unwrap();
        let map2 = MappingQ1::<2>::new();
        let fe_q2_2d = FeQ::<2>::new(2).unwrap();
        let dh2 = DoFHandler::distribute_dofs(&quad, &fe_q2_2d, &map2).unwrap();
        assert_eq!(dh2.n_dofs(), 25);
        assert_eq!(dh2.boundary_dofs().len(), 16);
        assert_eq!(dh2.boundary_dofs_for_component(0), dh2.boundary_dofs());
        assert!(dh2.boundary_dofs_for_component(1).is_empty());

        let hex = HexMesh::unit_cube(2).unwrap();
        let map3 = MappingQ1::<3>::new();
        let fe_q1_3d = FeQ::<3>::new(1).unwrap();
        let dh3_q1 = DoFHandler::distribute_dofs(&hex, &fe_q1_3d, &map3).unwrap();
        assert_eq!(dh3_q1.n_dofs(), 27);
        assert_eq!(dh3_q1.boundary_dofs().len(), 26);

        let fe_q2_3d = FeQ::<3>::new(2).unwrap();
        let dh3_q2 = DoFHandler::distribute_dofs(&hex, &fe_q2_3d, &map3).unwrap();
        assert_eq!(dh3_q2.n_dofs(), 125);
        assert_eq!(dh3_q2.boundary_dofs().len(), 98);
    }

    #[test]
    fn distribute_dofs_taylor_hood_and_mixed_system() {
        let quad = QuadMesh::unit_square(2).unwrap();
        let map2 = MappingQ1::<2>::new();
        let th = FESystem::<2>::taylor_hood(2).unwrap();
        let dh = DoFHandler::distribute_dofs(&quad, &th, &map2).unwrap();

        assert_eq!(dh.n_dofs(), 2 * 25 + 9);
        assert_eq!(dh.n_cells(), 4);
        assert_eq!(dh.n_components(), 3);
        assert_eq!(dh.dofs_per_cell(), 22);
        assert_eq!(dh.boundary_dofs_for_component(0).len(), 16);
        assert_eq!(dh.boundary_dofs_for_component(1).len(), 16);
        assert_eq!(dh.boundary_dofs_for_component(2).len(), 8);
        assert_eq!(dh.boundary_dofs().len(), 40);

        let mut coo = dh.new_coo_builder();
        coo.add(0, 0, 1.0).unwrap();
        let csr = coo.into_csr().unwrap();
        assert_eq!(csr.rows(), 59);
        assert_eq!(csr.cols(), 59);

        let mixed = FESystem::<2>::new(vec![
            (Box::new(FeQ::<2>::new(1).unwrap()), 1),
            (Box::new(FeDgq::<2>::new(1).unwrap()), 1),
        ])
        .unwrap();
        let dh_mixed = DoFHandler::distribute_dofs(&quad, &mixed, &map2).unwrap();
        assert_eq!(dh_mixed.n_dofs(), 9 + 16);
        assert_eq!(dh_mixed.boundary_dofs_for_component(0).len(), 8);
        assert!(dh_mixed.boundary_dofs_for_component(1).is_empty());
        for c in 0..dh_mixed.n_cells() {
            let cdofs = dh_mixed.cell_dofs(c).unwrap();
            assert_eq!(cdofs.len(), 8);
            for &dof in &cdofs[0..4] {
                assert_eq!(dh_mixed.dof_component(dof).unwrap(), 0);
            }
            for &dof in &cdofs[4..8] {
                assert_eq!(dh_mixed.dof_component(dof).unwrap(), 1);
            }
        }
    }

    #[test]
    fn quantize_rejects_non_finite_and_out_of_range() {
        assert!(quantize_coord(f64::NAN).is_err());
        assert!(quantize_coord(f64::INFINITY).is_err());
        assert!(quantize_coord(1e12).is_err());
        assert_eq!(quantize_coord(-0.0).unwrap(), 0);
        assert_eq!(quantize_coord(0.0).unwrap(), 0);
    }

    #[test]
    fn reference_face_numbering_is_frozen_for_2d_and_axis_pairs_elsewhere() {
        // DIM = 2 keeps the frozen deal.II order: y=0, x=1, y=1, x=0.
        assert!(point_on_reference_face(Point([0.4, 0.0]), 0));
        assert!(point_on_reference_face(Point([1.0, 0.6]), 1));
        assert!(point_on_reference_face(Point([0.7, 1.0]), 2));
        assert!(point_on_reference_face(Point([0.0, 0.2]), 3));
        assert!(!point_on_reference_face(Point([0.0, 0.5]), 1));

        // DIM = 3 and higher pair faces by axis, `axis = face / 2`.
        assert!(point_on_reference_face(Point([0.5, 0.5, 0.0]), 4));
        assert!(point_on_reference_face(Point([0.5, 0.5, 1.0]), 5));
        assert!(point_on_reference_face(Point([0.5, 0.5, 0.5, 0.0]), 6));
        assert!(point_on_reference_face(Point([0.5, 0.5, 0.5, 1.0]), 7));
        assert!(!point_on_reference_face(Point([0.5, 0.5, 0.5, 0.25]), 7));
        assert!(!point_on_reference_face(Point([0.5, 0.5, 0.5, 0.5]), 8));
    }
}
