// priv_shaped_product - products of a matrix with a set whose elements are tensors
//
// As NumPy's matmul on the elements: M X multiplies the second last axis of every element X, X M
// the last one, and the axes before them broadcast. A matrix (k, h) maps every channel of an image
// (c, h, w) alike, matrices (c, k, h) each channel by its own. The axes of M beyond those of an
// element are the batch of the set.
//
// Syntax:
//           [y, shape] = priv_shaped_product(S, M, x, generators, right);
//
// Inputs:
//           S - a set with elements of the shape (elem...), of rank 2 or more
//           M - a matrix (..., k, h) for M X, (..., w, k) for X M
//           x - its center or bounds (batch..., n), or its generators (batch..., m, n)
//           generators - whether x has the axis of the generators
//           right - whether the product is X M
//
// Outputs:
//           y - the products as vectors of their entries (batch..., n2)
//           shape - the shape of the new elements (elem...)
//
// See also: ContSet::shaped, Zonotope::linear_map, priv_flat

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       31-December-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's sets hold column vectors.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"

#include <utility>

namespace cora::sets {

/// Raises Error::dimension_mismatch if M does not fit the elements of S.
void priv_check_shaped_product(const ContSet &S, const Tensor &M, bool right);

/// The matrix with the axes that make it broadcast over x (see priv_shaped_product).
Tensor priv_broadcast_matrix(const ContSet &S, const Tensor &M, bool generators);

/// y (batch..., elem...) as vectors of the entries, and the shape of the elements, of the rank of
/// those of S.
std::pair<Tensor, Shape> priv_flat_like(const ContSet &S, const Tensor &y);

/// M X, or X M, of the elements of x.
std::pair<Tensor, Shape> priv_shaped_product(const ContSet &S, const Tensor &M, const Tensor &x,
                                             bool generators, bool right);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
