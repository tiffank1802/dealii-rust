use dealii_rust_v2::Result;
use dealii_rust_v2::fe::{FESystem, FeDgq, FeQ};
use dealii_rust_v2::hp::FECollection;

fn expect_error<T>(result: Result<T>, expected: &str) {
    match result {
        Ok(_) => panic!("expected error {expected:?}, got Ok"),
        Err(error) => assert_eq!(error.to_string(), expected),
    }
}

#[test]
fn empty_collection_has_no_elements() {
    let collection = FECollection::<2>::new();

    assert_eq!(collection.size(), 0);
    assert!(collection.is_empty());
    expect_error(collection.get(0), "finite element index out of bounds");
    expect_error(
        collection.n_components(),
        "finite element collection is empty",
    );
    assert_eq!(collection.find_index(|_| true), None);
}

#[test]
fn add_get_and_size_preserve_insertion_order() {
    let mut collection = FECollection::<2>::new();

    assert_eq!(
        collection.add(Box::new(FeQ::<2>::new(1).unwrap())).unwrap(),
        0
    );
    assert_eq!(
        collection.add(Box::new(FeQ::<2>::new(2).unwrap())).unwrap(),
        1
    );
    assert_eq!(
        collection
            .add(Box::new(FeDgq::<2>::new(0).unwrap()))
            .unwrap(),
        2
    );

    assert_eq!(collection.size(), 3);
    assert!(!collection.is_empty());
    assert_eq!(collection.get(0).unwrap().n_dofs_per_cell(), 4);
    assert_eq!(collection.get(1).unwrap().n_dofs_per_cell(), 9);
    assert_eq!(collection.get(2).unwrap().n_dofs_per_cell(), 1);
    assert_eq!(collection.n_components().unwrap(), 1);
    expect_error(collection.get(3), "finite element index out of bounds");
}

#[test]
fn add_rejects_component_mismatch() {
    let mut collection = FECollection::<2>::new();
    collection.add(Box::new(FeQ::<2>::new(1).unwrap())).unwrap();

    let vector_element = FESystem::<2>::vector_q(1).unwrap();
    expect_error(
        collection.add(Box::new(vector_element)),
        "finite element component count does not match the collection",
    );
    assert_eq!(collection.size(), 1);
}

#[test]
fn find_index_locates_the_first_matching_element() {
    let mut collection = FECollection::<2>::new();
    collection.add(Box::new(FeQ::<2>::new(1).unwrap())).unwrap();
    collection.add(Box::new(FeQ::<2>::new(2).unwrap())).unwrap();

    assert_eq!(
        collection.find_index(|fe| fe.n_dofs_per_cell() == 9),
        Some(1)
    );
    assert_eq!(collection.find_index(|fe| fe.n_dofs_per_cell() == 16), None);
    assert_eq!(collection.find_index(|fe| !fe.is_continuous()), None);
}

#[test]
fn compatibility_requires_matching_components_continuity_and_topology() {
    let mut collection = FECollection::<2>::new();
    let q1 = collection.add(Box::new(FeQ::<2>::new(1).unwrap())).unwrap();
    let q1_again = collection.add(Box::new(FeQ::<2>::new(1).unwrap())).unwrap();
    let q2 = collection.add(Box::new(FeQ::<2>::new(2).unwrap())).unwrap();
    let dg1 = collection
        .add(Box::new(FeDgq::<2>::new(1).unwrap()))
        .unwrap();
    let dg3 = collection
        .add(Box::new(FeDgq::<2>::new(3).unwrap()))
        .unwrap();

    assert!(collection.compatible(q1, q1_again).unwrap());
    assert!(!collection.compatible(q1, q2).unwrap());
    // Discontinuous elements share no interface DoFs, so different orders are compatible.
    assert!(collection.compatible(dg1, dg3).unwrap());
    assert!(!collection.compatible(q1, dg1).unwrap());
    expect_error(
        collection.compatible(q1, 99),
        "finite element index out of bounds",
    );
}

#[test]
fn collection_is_debug_and_default_constructible() {
    let collection = FECollection::<3>::default();
    assert_eq!(collection.size(), 0);
    assert!(format!("{collection:?}").contains("FECollection"));
}
