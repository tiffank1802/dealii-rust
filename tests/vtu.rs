use dealii_rust::grid::Mesh2;
use dealii_rust::hex::HexMesh;
use dealii_rust::quad::QuadMesh;
use dealii_rust::tetra::TetMesh;
use dealii_rust::vtu::{VtuCellType, VtuDocument, VtuField};

fn extract_data_array_body<'a>(xml: &'a str, name: &str) -> &'a str {
    let marker = format!("Name=\"{}\"", name);
    let start_attr = xml
        .find(&marker)
        .unwrap_or_else(|| panic!("missing DataArray with {}", marker));
    let after_open = xml[start_attr..]
        .find('>')
        .map(|offset| start_attr + offset + 1)
        .expect("missing closing '>' on DataArray start tag");
    let end_tag = xml[after_open..]
        .find("</DataArray>")
        .map(|offset| after_open + offset)
        .expect("missing </DataArray> tag");
    &xml[after_open..end_tag]
}

fn parse_usize_tokens(xml: &str, name: &str) -> Vec<usize> {
    extract_data_array_body(xml, name)
        .split_whitespace()
        .map(|tok| {
            tok.parse::<usize>()
                .unwrap_or_else(|e| panic!("failed to parse usize '{}' in {}: {}", tok, name, e))
        })
        .collect()
}

fn parse_f64_tokens(xml: &str, name: &str) -> Vec<f64> {
    extract_data_array_body(xml, name)
        .split_whitespace()
        .map(|tok| {
            tok.parse::<f64>()
                .unwrap_or_else(|e| panic!("failed to parse f64 '{}' in {}: {}", tok, name, e))
        })
        .collect()
}

fn assert_common_vtu_envelope(xml: &str, expected_points: usize, expected_cells: usize) {
    assert!(xml.contains("<?xml version=\"1.0\"?>"));
    assert!(xml.contains(
        "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">"
    ));
    assert!(xml.contains("<UnstructuredGrid>"));
    assert!(xml.contains(&format!(
        "<Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">",
        expected_points, expected_cells
    )));
    assert!(xml.contains("<PointData>"));
    assert!(xml.contains("</PointData>"));
    assert!(xml.contains("<CellData>"));
    assert!(xml.contains("</CellData>"));
    assert!(xml.contains("<Points>"));
    assert!(xml.contains("</Points>"));
    assert!(xml.contains("<Cells>"));
    assert!(xml.contains("</Cells>"));
    assert!(xml.contains("</Piece>"));
    assert!(xml.contains("</UnstructuredGrid>"));
    assert!(xml.contains("</VTKFile>"));
}

#[test]
fn vtu_exports_all_four_mesh_families_with_valid_xml_structure() {
    let tri_mesh = Mesh2::unit_square(1).unwrap();
    let tri_doc = VtuDocument::from_mesh2(&tri_mesh);
    let tri_xml = tri_doc.to_xml_string();
    assert_common_vtu_envelope(&tri_xml, 4, 2);
    assert_eq!(parse_usize_tokens(&tri_xml, "types"), vec![5, 5]);
    assert_eq!(parse_usize_tokens(&tri_xml, "offsets"), vec![3, 6]);
    assert_eq!(parse_usize_tokens(&tri_xml, "connectivity").len(), 6);
    assert_eq!(parse_f64_tokens(&tri_xml, "Points").len(), 12);

    let quad_mesh = QuadMesh::unit_square(1).unwrap();
    let quad_doc = VtuDocument::from_quad_mesh(&quad_mesh);
    let quad_xml = quad_doc.to_xml_string();
    assert_common_vtu_envelope(&quad_xml, 4, 1);
    assert_eq!(parse_usize_tokens(&quad_xml, "types"), vec![9]);
    assert_eq!(parse_usize_tokens(&quad_xml, "offsets"), vec![4]);
    assert_eq!(parse_usize_tokens(&quad_xml, "connectivity").len(), 4);
    assert_eq!(parse_f64_tokens(&quad_xml, "Points").len(), 12);

    let tet_mesh = TetMesh::unit_cube(1).unwrap();
    let tet_doc = VtuDocument::from_tet_mesh(&tet_mesh);
    let tet_xml = tet_doc.to_xml_string();
    assert_common_vtu_envelope(&tet_xml, 8, 6);
    assert_eq!(parse_usize_tokens(&tet_xml, "types"), vec![10; 6]);
    assert_eq!(
        parse_usize_tokens(&tet_xml, "offsets"),
        vec![4, 8, 12, 16, 20, 24]
    );
    assert_eq!(parse_usize_tokens(&tet_xml, "connectivity").len(), 24);
    assert_eq!(parse_f64_tokens(&tet_xml, "Points").len(), 24);

    let hex_mesh = HexMesh::unit_cube(1).unwrap();
    let hex_doc = VtuDocument::from_hex_mesh(&hex_mesh);
    let hex_xml = hex_doc.to_xml_string();
    assert_common_vtu_envelope(&hex_xml, 8, 1);
    assert_eq!(parse_usize_tokens(&hex_xml, "types"), vec![12]);
    assert_eq!(parse_usize_tokens(&hex_xml, "offsets"), vec![8]);
    assert_eq!(parse_usize_tokens(&hex_xml, "connectivity").len(), 8);
    assert_eq!(parse_f64_tokens(&hex_xml, "Points").len(), 24);
}

#[test]
fn vtu_exports_multiple_scalar_and_vector_point_and_cell_fields() {
    let mesh = QuadMesh::unit_square(1).unwrap();
    let mut doc = VtuDocument::from_quad_mesh(&mesh);

    doc.add_point_scalar("pressure", vec![1.0, 2.0, 3.0, 4.0])
        .unwrap()
        .add_point_scalar("temperature", vec![300.0, 301.5, 302.5, 304.0])
        .unwrap()
        .add_point_vector2(
            "velocity_2d",
            vec![[1.0, 0.5], [2.0, -0.5], [0.0, 1.0], [-1.0, 0.25]],
        )
        .unwrap()
        .add_point_vector3(
            "flux_3d",
            vec![
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6],
                [0.7, 0.8, 0.9],
                [1.0, 1.1, 1.2],
            ],
        )
        .unwrap()
        .add_cell_scalar("material_id", vec![7.0])
        .unwrap()
        .add_cell_scalar("error_indicator", vec![0.0625])
        .unwrap();

    assert_eq!(doc.point_fields().len(), 4);
    assert_eq!(doc.cell_fields().len(), 2);
    assert!(matches!(
        &doc.point_fields()[2],
        VtuField::Vector { name, values } if name == "velocity_2d" && values[0] == [1.0, 0.5, 0.0]
    ));

    let mut written = Vec::new();
    doc.write(&mut written).unwrap();
    let written_xml = String::from_utf8(written).unwrap();
    let xml = doc.to_xml_string();
    assert_eq!(written_xml, xml);

    assert_common_vtu_envelope(&xml, 4, 1);
    assert!(xml.contains("Name=\"pressure\" NumberOfComponents=\"1\""));
    assert!(xml.contains("Name=\"temperature\" NumberOfComponents=\"1\""));
    assert!(xml.contains("Name=\"velocity_2d\" NumberOfComponents=\"3\""));
    assert!(xml.contains("Name=\"flux_3d\" NumberOfComponents=\"3\""));
    assert!(xml.contains("Name=\"material_id\" NumberOfComponents=\"1\""));
    assert!(xml.contains("Name=\"error_indicator\" NumberOfComponents=\"1\""));

    assert_eq!(parse_f64_tokens(&xml, "pressure"), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        parse_f64_tokens(&xml, "temperature"),
        vec![300.0, 301.5, 302.5, 304.0]
    );
    assert_eq!(
        parse_f64_tokens(&xml, "velocity_2d"),
        vec![1.0, 0.5, 0.0, 2.0, -0.5, 0.0, 0.0, 1.0, 0.0, -1.0, 0.25, 0.0]
    );
    assert_eq!(
        parse_f64_tokens(&xml, "flux_3d"),
        vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
    );
    assert_eq!(parse_f64_tokens(&xml, "material_id"), vec![7.0]);
    assert_eq!(parse_f64_tokens(&xml, "error_indicator"), vec![0.0625]);
}

#[test]
fn vtu_rejects_mismatched_lengths_nonfinite_and_bad_names() {
    assert!(VtuDocument::new(vec![[0.0, 0.0, f64::NAN]], vec![]).is_err());
    assert!(VtuDocument::new(vec![[0.0, f64::INFINITY, 0.0]], vec![]).is_err());
    assert!(VtuDocument::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![(VtuCellType::Triangle, vec![0, 1, 3])]
    )
    .is_err());
    assert!(VtuDocument::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0]
        ],
        vec![(VtuCellType::Triangle, vec![0, 1, 2, 3])]
    )
    .is_err());
    assert!(VtuDocument::new(
        vec![[0.0, 0.0, 0.0]; 6],
        vec![(VtuCellType::QuadraticTriangle, vec![0, 1, 2])]
    )
    .is_err());

    let mesh = Mesh2::unit_square(1).unwrap();
    let mut doc = VtuDocument::from_mesh2(&mesh);

    assert!(doc.add_point_scalar("u", vec![1.0, 2.0, 3.0]).is_err());
    assert!(doc.add_point_scalar("u", vec![1.0; 5]).is_err());
    assert!(doc.add_point_vector2("v2", vec![[1.0, 2.0]; 3]).is_err());
    assert!(doc
        .add_point_vector3("v3", vec![[1.0, 2.0, 3.0]; 5])
        .is_err());
    assert!(doc.add_cell_scalar("c", vec![1.0]).is_err());
    assert!(doc.add_cell_scalar("c", vec![1.0, 2.0, 3.0]).is_err());

    assert!(doc
        .add_point_scalar("u", vec![1.0, f64::NAN, 3.0, 4.0])
        .is_err());
    assert!(doc
        .add_point_vector2(
            "v2",
            vec![[1.0, 0.0], [f64::INFINITY, 0.0], [0.0, 0.0], [0.0, 0.0]]
        )
        .is_err());
    assert!(doc
        .add_point_vector3(
            "v3",
            vec![
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, f64::NEG_INFINITY],
                [0.0, 0.0, 0.0]
            ]
        )
        .is_err());
    assert!(doc.add_cell_scalar("c", vec![1.0, f64::NAN]).is_err());

    for bad_name in [
        "",
        "bad name",
        "bad\tname",
        "bad\nname",
        "bad<name",
        "bad>name",
        "bad\"name",
        "bad&name",
        "bad'name",
    ] {
        assert!(doc.add_point_scalar(bad_name, vec![1.0; 4]).is_err());
        assert!(doc
            .add_point_vector2(bad_name, vec![[1.0, 2.0]; 4])
            .is_err());
        assert!(doc
            .add_point_vector3(bad_name, vec![[1.0, 2.0, 3.0]; 4])
            .is_err());
        assert!(doc.add_cell_scalar(bad_name, vec![1.0; 2]).is_err());
    }

    assert!(doc.point_fields().is_empty());
    assert!(doc.cell_fields().is_empty());
}

#[test]
fn vtu_supports_higher_order_quadratic_cells() {
    let points = vec![
        // 6-node QuadraticTriangle vertices (0..=5)
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.0],
        // 9-node BiQuadraticQuad vertices (6..=14)
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.5, 0.0, 0.0],
        [2.0, 0.5, 0.0],
        [1.5, 1.0, 0.0],
        [1.0, 0.5, 0.0],
        [1.5, 0.5, 0.0],
    ];
    let cells = vec![
        (VtuCellType::QuadraticTriangle, vec![0, 1, 2, 3, 4, 5]),
        (
            VtuCellType::BiQuadraticQuad,
            vec![6, 7, 8, 9, 10, 11, 12, 13, 14],
        ),
    ];

    assert_eq!(VtuCellType::QuadraticTriangle.vtk_id(), 22);
    assert_eq!(VtuCellType::QuadraticTriangle.vertex_count(), 6);
    assert_eq!(VtuCellType::BiQuadraticQuad.vtk_id(), 28);
    assert_eq!(VtuCellType::BiQuadraticQuad.vertex_count(), 9);

    let mut doc = VtuDocument::new(points, cells).unwrap();
    let nodal_values: Vec<f64> = (0..15).map(|i| i as f64 * 0.5).collect();
    doc.add_point_scalar("p2_q2_solution", nodal_values.clone())
        .unwrap()
        .add_cell_scalar("order", vec![2.0, 2.0])
        .unwrap();

    let xml = doc.to_xml_string();
    assert_common_vtu_envelope(&xml, 15, 2);
    assert_eq!(parse_usize_tokens(&xml, "types"), vec![22, 28]);
    assert_eq!(parse_usize_tokens(&xml, "offsets"), vec![6, 15]);
    assert_eq!(
        parse_usize_tokens(&xml, "connectivity"),
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    );
    assert_eq!(parse_f64_tokens(&xml, "p2_q2_solution"), nodal_values);
    assert_eq!(parse_f64_tokens(&xml, "order"), vec![2.0, 2.0]);
}
