#![forbid(unsafe_code)]

//! Electromagnetic conformity markers and family classification for finite
//! elements (`H(curl)` and `H(div)`).
//!
//! [`HcurlElement`] and [`HdivElement`] are marker traits implemented by
//! [`FeNedelec`], [`FeRaviartThomas`], and [`FESystem`]. Because a `FESystem`
//! stores type-erased base elements, its conformity is decided at runtime from
//! the mapping kind of every local DoF: it qualifies only when *all* blocks do.
//! [`element_family`] performs the same classification for any element without
//! requiring the marker bound.
//!
//! A DoF is considered `H(curl)`-conforming when it uses the covariant Piola
//! transformation and owns exactly `DIM` block components, and
//! `H(div)`-conforming when it uses the contravariant Piola transformation with
//! `DIM` block components.
//!
//! All algorithms are implemented from first principles under ADR-0002 with
//! zero external dependencies and `#![forbid(unsafe_code)]`.

use crate::base::Scalar;
use crate::fe::{FESystem, FeNedelec, FeRaviartThomas, FiniteElement, MappingKind};

/// Coarse electromagnetic family of a finite element.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum ElementFamily {
    /// Every local DoF is covariant-Piola mapped onto `DIM` components.
    Hcurl,
    /// Every local DoF is contravariant-Piola mapped onto `DIM` components.
    Hdiv,
    /// Scalar, mixed, or otherwise not a single Piola family.
    Other,
}

/// Classify an element from the mapping kind and component count of every DoF.
fn dof_family<const DIM: usize, T, E: FiniteElement<DIM, T> + ?Sized>(
    element: &E,
) -> ElementFamily {
    let n_dofs = element.n_dofs_per_cell();
    if n_dofs == 0 {
        return ElementFamily::Other;
    }
    let conforms = |kind: MappingKind| {
        (0..n_dofs)
            .all(|i| element.dof_mapping_kind(i) == kind && element.dof_component_count(i) == DIM)
    };
    if conforms(MappingKind::PiolaCovariant) {
        ElementFamily::Hcurl
    } else if conforms(MappingKind::PiolaContravariant) {
        ElementFamily::Hdiv
    } else {
        ElementFamily::Other
    }
}

/// Electromagnetic family of `element`, inferred from its local DoFs.
///
/// Elements whose DoFs are all covariant-Piola mapped onto `DIM` components
/// classify as [`ElementFamily::Hcurl`]; all contravariant ones as
/// [`ElementFamily::Hdiv`]; everything else (scalars, mixed systems, Lagrange
/// vector fields) as [`ElementFamily::Other`].
pub fn element_family<const DIM: usize, T: Scalar>(
    element: &dyn FiniteElement<DIM, T>,
) -> ElementFamily {
    dof_family::<DIM, T, dyn FiniteElement<DIM, T>>(element)
}

/// Marker trait for `H(curl)`-conforming finite elements.
///
/// The trait bound rejects non-conforming element types at compile time.
/// [`FESystem`] is type-erased, so it implements the marker unconditionally and
/// [`Self::is_hcurl_conforming`] decides at runtime whether every block
/// qualifies.
pub trait HcurlElement<const DIM: usize, T = f64>: FiniteElement<DIM, T> {
    /// Whether every local DoF is covariant-Piola mapped onto `DIM` components.
    fn is_hcurl_conforming(&self) -> bool {
        dof_family::<DIM, T, Self>(self) == ElementFamily::Hcurl
    }
}

/// Marker trait for `H(div)`-conforming finite elements.
///
/// The trait bound rejects non-conforming element types at compile time.
/// [`FESystem`] is type-erased, so it implements the marker unconditionally and
/// [`Self::is_hdiv_conforming`] decides at runtime whether every block
/// qualifies.
pub trait HdivElement<const DIM: usize, T = f64>: FiniteElement<DIM, T> {
    /// Whether every local DoF is contravariant-Piola mapped onto `DIM` components.
    fn is_hdiv_conforming(&self) -> bool {
        dof_family::<DIM, T, Self>(self) == ElementFamily::Hdiv
    }
}

impl<const DIM: usize, T: Scalar> HcurlElement<DIM, T> for FeNedelec<DIM, T> {}

impl<const DIM: usize, T: Scalar> HdivElement<DIM, T> for FeRaviartThomas<DIM, T> {}

impl<const DIM: usize, T: Scalar> HcurlElement<DIM, T> for FESystem<DIM, T> {}

impl<const DIM: usize, T: Scalar> HdivElement<DIM, T> for FESystem<DIM, T> {}
