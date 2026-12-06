#![forbid(unsafe_code)]

//! Ordered heterogeneous collection of finite elements for hp adaptivity.
//!
//! [`FECollection`] stores one element per hp index. It owns boxed trait
//! objects, so all elements must share the same scalar `T` and reference
//! dimension `DIM`, and every element must expose the same number of solution
//! components. Element compatibility is checked structurally, without dynamic
//! type information.

use crate::base::Scalar;
use crate::fe::FiniteElement;
use crate::{Result, error};
use std::fmt;

/// Ordered collection of finite elements indexed by hp index.
///
/// The insertion order defines the hp index: index `0` is the first element
/// added. Collections are heterogeneous in polynomial degree and continuity,
/// but every element must have the same number of solution components.
pub struct FECollection<const DIM: usize, T: Scalar = f64> {
    elements: Vec<Box<dyn FiniteElement<DIM, T>>>,
}

impl<const DIM: usize, T: Scalar> FECollection<DIM, T> {
    /// Create an empty collection.
    pub fn new() -> Self {
        Self {
            elements: Vec::new(),
        }
    }

    /// Number of elements in the collection.
    pub fn size(&self) -> usize {
        self.elements.len()
    }

    /// Whether the collection holds no elements.
    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }

    /// Append `element` and return its hp index.
    ///
    /// Rejects elements with zero components or zero DoFs, and elements whose
    /// component count differs from the first element already stored.
    pub fn add(&mut self, element: Box<dyn FiniteElement<DIM, T>>) -> Result<usize> {
        if element.n_components() == 0 {
            return Err(error("finite element must have at least one component"));
        }
        if element.n_dofs_per_cell() == 0 {
            return Err(error(
                "finite element must have at least one degree of freedom",
            ));
        }
        if let Some(first) = self.elements.first() {
            if first.n_components() != element.n_components() {
                return Err(error(
                    "finite element component count does not match the collection",
                ));
            }
        }
        self.elements.push(element);
        Ok(self.elements.len() - 1)
    }

    /// Borrow the element with hp index `index`.
    pub fn get(&self, index: usize) -> Result<&dyn FiniteElement<DIM, T>> {
        self.elements
            .get(index)
            .map(|element| element.as_ref())
            .ok_or_else(|| error("finite element index out of bounds"))
    }

    /// Number of solution components shared by every element.
    ///
    /// Returns an error when the collection is empty.
    pub fn n_components(&self) -> Result<usize> {
        self.elements
            .first()
            .map(|element| element.n_components())
            .ok_or_else(|| error("finite element collection is empty"))
    }

    /// Index of the first element satisfying `predicate`, if any.
    ///
    /// This is the active-index lookup used when a cell needs the hp index of
    /// an element matching some criterion (degree, DoF count, continuity, ...).
    pub fn find_index(
        &self,
        mut predicate: impl FnMut(&dyn FiniteElement<DIM, T>) -> bool,
    ) -> Option<usize> {
        self.elements
            .iter()
            .position(|element| predicate(element.as_ref()))
    }

    /// Whether elements `first` and `second` can share an interface.
    ///
    /// Two elements are compatible when they have the same number of
    /// components and the same continuity. Continuous elements must also agree
    /// on their topological DoF distribution (vertex/edge/face/cell counts);
    /// discontinuous elements share no interface DoFs, so any order is
    /// compatible.
    pub fn compatible(&self, first: usize, second: usize) -> Result<bool> {
        let first = self.get(first)?;
        let second = self.get(second)?;
        if first.n_components() != second.n_components() {
            return Ok(false);
        }
        if first.is_continuous() != second.is_continuous() {
            return Ok(false);
        }
        if first.is_continuous() {
            Ok(first.topology() == second.topology())
        } else {
            Ok(true)
        }
    }
}

impl<const DIM: usize, T: Scalar> Default for FECollection<DIM, T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const DIM: usize, T: Scalar> fmt::Debug for FECollection<DIM, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FECollection")
            .field("size", &self.elements.len())
            .field(
                "n_components",
                &self.elements.first().map(|element| element.n_components()),
            )
            .finish()
    }
}
