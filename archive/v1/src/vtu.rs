//! VTK XML UnstructuredGrid (`.vtu`) export for all supported mesh families.
//!
//! Produces ASCII VTK XML (`version="0.1"`) compatible with ParaView and VTK,
//! supporting linear simplex/tensor cells as well as higher-order quadratic
//! elements and multiple point/cell scalar and vector fields.

use crate::base::{Point2, Point3};
use crate::grid::Mesh2;
use crate::hex::HexMesh;
use crate::quad::QuadMesh;
use crate::tetra::TetMesh;
use crate::{error, Result};
use std::io::{self, Write};

/// VTK cell type identifiers supported by `.vtu` export.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum VtuCellType {
    /// Linear 3-node triangle (`VTK_TRIANGLE = 5`).
    Triangle = 5,
    /// Bilinear 4-node quadrilateral (`VTK_QUAD = 9`).
    Quad = 9,
    /// Linear 4-node tetrahedron (`VTK_TETRA = 10`).
    Tetra = 10,
    /// Trilinear 8-node hexahedron (`VTK_HEXAHEDRON = 12`).
    Hexahedron = 12,
    /// Quadratic 6-node triangle (`VTK_QUADRATIC_TRIANGLE = 22`).
    QuadraticTriangle = 22,
    /// Biquadratic 9-node quadrilateral (`VTK_BIQUADRATIC_QUAD = 28`).
    BiQuadraticQuad = 28,
}

impl VtuCellType {
    /// Numeric VTK cell type code emitted in the `types` DataArray.
    pub const fn vtk_id(self) -> u8 {
        self as u8
    }

    /// Expected number of vertex indices for one cell of this type.
    pub const fn vertex_count(self) -> usize {
        match self {
            Self::Triangle => 3,
            Self::Quad => 4,
            Self::Tetra => 4,
            Self::Hexahedron => 8,
            Self::QuadraticTriangle => 6,
            Self::BiQuadraticQuad => 9,
        }
    }
}

/// Named scalar or 3-component vector field attached to points or cells.
#[derive(Debug, Clone, PartialEq)]
pub enum VtuField {
    /// One `f64` value per point or cell (`NumberOfComponents="1"`).
    Scalar { name: String, values: Vec<f64> },
    /// Three `f64` components per point or cell (`NumberOfComponents="3"`).
    Vector { name: String, values: Vec<[f64; 3]> },
}

impl VtuField {
    /// Return the XML-safe field name.
    pub fn name(&self) -> &str {
        match self {
            Self::Scalar { name, .. } | Self::Vector { name, .. } => name,
        }
    }

    /// Number of components per entry (`1` for scalar, `3` for vector).
    pub const fn num_components(&self) -> usize {
        match self {
            Self::Scalar { .. } => 1,
            Self::Vector { .. } => 3,
        }
    }
}

/// In-memory VTK XML UnstructuredGrid (`.vtu`) document builder and writer.
#[derive(Debug, Clone, PartialEq)]
pub struct VtuDocument {
    points: Vec<[f64; 3]>,
    cells: Vec<(VtuCellType, Vec<usize>)>,
    point_fields: Vec<VtuField>,
    cell_fields: Vec<VtuField>,
}

impl VtuDocument {
    /// Construct a `.vtu` document from explicit 3D points and typed cells.
    ///
    /// Validates that all point coordinates are finite, every cell's vertex
    /// count matches its [`VtuCellType`], all vertex indices are in bounds, and
    /// the total connectivity length does not overflow `usize`.
    pub fn new(points: Vec<[f64; 3]>, cells: Vec<(VtuCellType, Vec<usize>)>) -> Result<Self> {
        if points
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
        {
            return Err(error("vtu point coordinates must be finite"));
        }
        let n_points = points.len();
        let mut total_connectivity: usize = 0;
        for (cell_type, vertices) in &cells {
            if vertices.len() != cell_type.vertex_count() {
                return Err(error("cell vertex count does not match VtuCellType"));
            }
            if vertices.iter().any(|&v| v >= n_points) {
                return Err(error("cell vertex index out of bounds"));
            }
            total_connectivity = total_connectivity
                .checked_add(vertices.len())
                .ok_or_else(|| error("vtu connectivity size overflow"))?;
        }
        Ok(Self {
            points,
            cells,
            point_fields: Vec::new(),
            cell_fields: Vec::new(),
        })
    }

    /// Build a `.vtu` document from a 2D triangle mesh (`z = 0.0`).
    pub fn from_mesh2(mesh: &Mesh2) -> Self {
        Self::from_2d_mesh(mesh.vertices(), mesh.cells(), VtuCellType::Triangle, |c| {
            vec![c[0].0, c[1].0, c[2].0]
        })
    }

    /// Build a `.vtu` document from a 2D quadrilateral mesh (`z = 0.0`).
    pub fn from_quad_mesh(mesh: &QuadMesh) -> Self {
        Self::from_2d_mesh(mesh.vertices(), mesh.cells(), VtuCellType::Quad, |c| {
            vec![c[0].0, c[1].0, c[2].0, c[3].0]
        })
    }

    /// Build a `.vtu` document from a 3D tetrahedral mesh.
    pub fn from_tet_mesh(mesh: &TetMesh) -> Self {
        Self::from_3d_mesh(mesh.vertices(), mesh.cells(), VtuCellType::Tetra, |c| {
            vec![c[0].0, c[1].0, c[2].0, c[3].0]
        })
    }

    /// Build a `.vtu` document from a 3D hexahedral mesh.
    pub fn from_hex_mesh(mesh: &HexMesh) -> Self {
        Self::from_3d_mesh(
            mesh.vertices(),
            mesh.cells(),
            VtuCellType::Hexahedron,
            |c| c.iter().map(|v| v.0).collect(),
        )
    }

    fn from_2d_mesh<V: Copy>(
        vertices: &[Point2],
        cells: &[V],
        cell_type: VtuCellType,
        indices_of: impl Fn(V) -> Vec<usize>,
    ) -> Self {
        let points = vertices.iter().map(|p| [p.x, p.y, 0.0]).collect();
        let cells = cells.iter().map(|&c| (cell_type, indices_of(c))).collect();
        Self {
            points,
            cells,
            point_fields: Vec::new(),
            cell_fields: Vec::new(),
        }
    }

    fn from_3d_mesh<V: Copy>(
        vertices: &[Point3],
        cells: &[V],
        cell_type: VtuCellType,
        indices_of: impl Fn(V) -> Vec<usize>,
    ) -> Self {
        let points = vertices.iter().map(|p| [p.x, p.y, p.z]).collect();
        let cells = cells.iter().map(|&c| (cell_type, indices_of(c))).collect();
        Self {
            points,
            cells,
            point_fields: Vec::new(),
            cell_fields: Vec::new(),
        }
    }

    /// Return the 3D point coordinates.
    pub fn points(&self) -> &[[f64; 3]] {
        &self.points
    }

    /// Return the typed cell connectivity entries.
    pub fn cells(&self) -> &[(VtuCellType, Vec<usize>)] {
        &self.cells
    }

    /// Return the attached point-data fields.
    pub fn point_fields(&self) -> &[VtuField] {
        &self.point_fields
    }

    /// Return the attached cell-data fields.
    pub fn cell_fields(&self) -> &[VtuField] {
        &self.cell_fields
    }

    /// Attach a scalar field defined at mesh points.
    pub fn add_point_scalar(&mut self, name: &str, values: Vec<f64>) -> Result<&mut Self> {
        validate_field_name(name)?;
        validate_length(values.len(), self.points.len(), "point")?;
        validate_finite_scalars(&values)?;
        self.point_fields.push(VtuField::Scalar {
            name: name.to_string(),
            values,
        });
        Ok(self)
    }

    /// Attach a 2D vector field defined at mesh points, padded with `z = 0.0`
    /// to satisfy the 3-component VTK/ParaView vector convention.
    pub fn add_point_vector2(&mut self, name: &str, values: Vec<[f64; 2]>) -> Result<&mut Self> {
        validate_field_name(name)?;
        validate_length(values.len(), self.points.len(), "point")?;
        if values
            .iter()
            .any(|v| !v[0].is_finite() || !v[1].is_finite())
        {
            return Err(error("field values must be finite"));
        }
        let padded = values.into_iter().map(|v| [v[0], v[1], 0.0]).collect();
        self.point_fields.push(VtuField::Vector {
            name: name.to_string(),
            values: padded,
        });
        Ok(self)
    }

    /// Attach a 3D vector field defined at mesh points.
    pub fn add_point_vector3(&mut self, name: &str, values: Vec<[f64; 3]>) -> Result<&mut Self> {
        validate_field_name(name)?;
        validate_length(values.len(), self.points.len(), "point")?;
        validate_finite_vectors(&values)?;
        self.point_fields.push(VtuField::Vector {
            name: name.to_string(),
            values,
        });
        Ok(self)
    }

    /// Attach a scalar field defined on mesh cells.
    pub fn add_cell_scalar(&mut self, name: &str, values: Vec<f64>) -> Result<&mut Self> {
        validate_field_name(name)?;
        validate_length(values.len(), self.cells.len(), "cell")?;
        validate_finite_scalars(&values)?;
        self.cell_fields.push(VtuField::Scalar {
            name: name.to_string(),
            values,
        });
        Ok(self)
    }

    /// Write the `.vtu` XML UnstructuredGrid document to `out`.
    pub fn write<W: Write>(&self, mut out: W) -> io::Result<()> {
        let mut offsets = Vec::with_capacity(self.cells.len());
        let mut running: usize = 0;
        for (_, vertices) in &self.cells {
            running = running.checked_add(vertices.len()).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "vtu connectivity overflow")
            })?;
            offsets.push(running);
        }
        let index_type = if self.points.len() <= i32::MAX as usize && running <= i32::MAX as usize {
            "Int32"
        } else {
            "Int64"
        };

        writeln!(out, "<?xml version=\"1.0\"?>")?;
        writeln!(
            out,
            "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">"
        )?;
        writeln!(out, "  <UnstructuredGrid>")?;
        writeln!(
            out,
            "    <Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">",
            self.points.len(),
            self.cells.len()
        )?;

        write_field_section(&mut out, "PointData", &self.point_fields)?;
        write_field_section(&mut out, "CellData", &self.cell_fields)?;

        writeln!(out, "      <Points>")?;
        writeln!(
            out,
            "        <DataArray type=\"Float64\" Name=\"Points\" NumberOfComponents=\"3\" format=\"ascii\">"
        )?;
        for p in &self.points {
            writeln!(out, "          {} {} {}", p[0], p[1], p[2])?;
        }
        writeln!(out, "        </DataArray>")?;
        writeln!(out, "      </Points>")?;

        writeln!(out, "      <Cells>")?;
        writeln!(
            out,
            "        <DataArray type=\"{}\" Name=\"connectivity\" format=\"ascii\">",
            index_type
        )?;
        for (_, vertices) in &self.cells {
            write!(out, "         ")?;
            for v in vertices {
                write!(out, " {}", v)?;
            }
            writeln!(out)?;
        }
        writeln!(out, "        </DataArray>")?;

        writeln!(
            out,
            "        <DataArray type=\"{}\" Name=\"offsets\" format=\"ascii\">",
            index_type
        )?;
        if !offsets.is_empty() {
            write!(out, "         ")?;
            for offset in &offsets {
                write!(out, " {}", offset)?;
            }
            writeln!(out)?;
        }
        writeln!(out, "        </DataArray>")?;

        writeln!(
            out,
            "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">"
        )?;
        if !self.cells.is_empty() {
            write!(out, "         ")?;
            for (cell_type, _) in &self.cells {
                write!(out, " {}", cell_type.vtk_id())?;
            }
            writeln!(out)?;
        }
        writeln!(out, "        </DataArray>")?;
        writeln!(out, "      </Cells>")?;

        writeln!(out, "    </Piece>")?;
        writeln!(out, "  </UnstructuredGrid>")?;
        writeln!(out, "</VTKFile>")?;
        Ok(())
    }

    /// Serialize the `.vtu` document into an XML `String`.
    pub fn to_xml_string(&self) -> String {
        let mut buf = Vec::new();
        self.write(&mut buf)
            .expect("writing VTU XML to an in-memory Vec<u8> cannot fail");
        String::from_utf8(buf).expect("VTU XML output is valid UTF-8")
    }
}

fn validate_field_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(error("vtu field name must not be empty"));
    }
    if name
        .chars()
        .any(|c| c.is_whitespace() || c.is_control() || matches!(c, '<' | '>' | '"' | '\'' | '&'))
    {
        return Err(error("vtu field name contains invalid XML characters"));
    }
    Ok(())
}

fn validate_length(actual: usize, expected: usize, kind: &str) -> Result<()> {
    if actual != expected {
        return Err(error(&format!(
            "{} field length {} does not match mesh {} count {}",
            kind, actual, kind, expected
        )));
    }
    Ok(())
}

fn validate_finite_scalars(values: &[f64]) -> Result<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(error("field values must be finite"));
    }
    Ok(())
}

fn validate_finite_vectors(values: &[[f64; 3]]) -> Result<()> {
    if values
        .iter()
        .any(|v| !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite())
    {
        return Err(error("field values must be finite"));
    }
    Ok(())
}

fn write_field_section<W: Write>(
    out: &mut W,
    section: &str,
    fields: &[VtuField],
) -> io::Result<()> {
    writeln!(out, "      <{}>", section)?;
    for field in fields {
        writeln!(
            out,
            "        <DataArray type=\"Float64\" Name=\"{}\" NumberOfComponents=\"{}\" format=\"ascii\">",
            field.name(),
            field.num_components()
        )?;
        match field {
            VtuField::Scalar { values, .. } => {
                for value in values {
                    writeln!(out, "          {}", value)?;
                }
            }
            VtuField::Vector { values, .. } => {
                for v in values {
                    writeln!(out, "          {} {} {}", v[0], v[1], v[2])?;
                }
            }
        }
        writeln!(out, "        </DataArray>")?;
    }
    writeln!(out, "      </{}>", section)?;
    Ok(())
}
