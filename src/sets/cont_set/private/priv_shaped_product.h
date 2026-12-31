// priv_shaped_product - products of a matrix with a set whose elements are tensors
//
// As NumPy's matmul on the elements: M X multiplies the second last axis of every element X, X M
// the last one, and the axes before them broadcast. A matrix (k, h) maps every channel of an image
// (c, h, w) alike, matrices (c, k, h) each channel by its own. The axes of M beyond those of an
// element are the batch of the set.
//
// Syntax:
//           [y, shape] = priv_shaped_product(S, M, x, generators, right);
//           Sv = priv_vector_product(S, v, right, product);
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

/// Whether the elements of S are tensors or matrices: its products are NumPy's matmul.
template <class S>
bool priv_has_elements(const S &set) {
    if constexpr (requires { set.elem_rank(); }) {
        if (set.elem_rank() == 2) {
            return true;
        }
    }
    return set.tensor_elements();
}

/// v as a matrix if it is one axis and S has elements: (k, 1) for S v, (1, k) for v S.
template <class S>
Tensor priv_as_matrix(const S &set, const Tensor &v, bool right) {
    return v.ndim() == 1 && priv_has_elements(set) ? v.expand_dims(right ? -1 : 0) : v;
}

/// S v or v S for a one-axis v, as NumPy's matmul: the product by v as a matrix, without the axis
/// of the elements that v ran over. product(M) is the product of S by the matrix M.
template <class S, class Product>
S priv_vector_product(const S &set, const Tensor &v, bool right, const Product &product) {
    Shape elem = set.tensor_shape();
    if constexpr (requires { set.elem_shape(); }) {
        if (!set.tensor_elements()) {
            elem = set.elem_shape();
        }
    }
    const int64_t gone = elem.size() - (right ? 1 : 2);
    Shape left;
    for (int64_t i = 0; i < elem.size(); ++i) {
        if (i != gone) {
            left.push_back(elem[i]);
        }
    }
    return sets::with_tensor_shape(product(priv_as_matrix(set, v, right)), left);
}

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
