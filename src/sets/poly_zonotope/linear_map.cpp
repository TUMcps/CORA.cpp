// linear_map - the image of a polynomial zonotope under a matrix or an interval matrix
//
// A matrix M maps the center and the generators and keeps the factors: the image is exact. An
// interval matrix [M] = Mc + [-R, R] maps the center and the generators by Mc, the center of its
// bounds (an infinite bound stays infinite), and adds the independent generators diag(R s), where s
// is |center| + radius of the interval enclosure of the set per coordinate: the image is an
// enclosure.
//
// A set of tensors (ContSet::tensor_shape) takes a matrix by NumPy's matmul on its elements: M X on
// the second last axis, X M (matmul_right) on the last one, a one-axis M takes its axis. An
// interval matrix maps the vectors.
//
// Syntax:
//           S = pZ.linear_map(M);
//           S = pZ.linear_map(Mint);
//           S = pZ.matmul_right(M);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           M - a matrix (k, n); Error::dimension_mismatch if it has not n columns
//           Mint - an interval matrix with bounds (k, n); Error::dimension_mismatch otherwise
//
// Outputs:
//           S - the image, of dimension k: exact for M, an enclosure for Mint
//
// See also: plus, enclose

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_shaped_product.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Tensors -----------------------------------------------------------------------------------------

/// M X, or X M, for every element X of a polynomial zonotope of tensors.
PolyZonotope aux_shaped(const PolyZonotope &S, const Tensor &M, bool right) {
    const auto [c, shape] = priv_shaped_product(S, M, S.center(), false, right);
    const Tensor G = priv_shaped_product(S, M, S.generators(), true, right).first;
    const Tensor GI = priv_shaped_product(S, M, S.independent_generators(), true, right).first;
    return with_tensor_shape(PolyZonotope(c, G, GI, S.exponents(), S.ids(), detail::Normalized{}),
                             shape);
}


/// M X, or X M, as NumPy's matmul: a one-axis M takes its axis of the elements.
PolyZonotope aux_elements(const PolyZonotope &S, const Tensor &M, bool right) {
    if (M.ndim() == 1) {
        return priv_vector_product(S, M, right,
                                   [&](const Tensor &N) { return aux_shaped(S, N, right); });
    }
    return aux_shaped(S, M, right);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::linear_map are wrong.
void aux_check_inputs(const PolyZonotope &self, const Tensor &M) {
    if (self.tensor_elements()) {
        if (!(M.ndim() <= std::max<int64_t>(2, self.tensor_shape().size()))) {
            CORA_FAIL(Error::dimension_mismatch, "a batch of matrices, of the shape " +
                                                     shape_text(M.shape()) +
                                                     ", gives a batch of sets, which a "
                                                     "PolyZonotope does not hold");
        }
        return priv_check_shaped_product(self, M, false);
    }
    if (!(M.ndim() == 2 && M.shape()[1] == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the matrix needs " + std::to_string(self.dim()) +
                                                 " columns, got the shape " +
                                                 shape_text(M.shape()));
    }
}

/// Raises if the inputs of PolyZonotope::matmul_right are wrong.
void aux_check_inputs(const Tensor &M, const PolyZonotope &self) {
    if (self.tensor_elements()) {
        priv_check_shaped_product(self, priv_as_matrix(self, M, true), true);
    }
}

/// Raises if the inputs of PolyZonotope::linear_map are wrong.
void aux_check_inputs(const PolyZonotope &self, const Interval &M) {
    if (!(M.elem_rank() == 2 && M.inf().ndim() == 2 && M.inf().shape()[1] == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the interval matrix needs " +
                                                 std::to_string(self.dim()) + " columns, got " +
                                                 shape_text(M.inf().shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, priv_as_matrix(*this, M, false));
    }

    // 1. tensors: NumPy's matmul on the elements
    if (tensor_elements()) {
        return aux_elements(*this, M, false);
    }
    // 2. on the rows: c M' and G M', GI M'
    const auto [c, G] = Tensor::zonotope_linear_map(M, c_, G_);
    // 3. the image
    return {c, G, GI_.matmul(M.matrix_transpose()), E_, id_, detail::Normalized{}};
}

PolyZonotope PolyZonotope::linear_map(const Interval &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M);
    }

    // 1. center and radius of the matrix; largest |x| of the set, |center| + rad of its enclosure
    const Tensor Mc = (M.sup() + M.inf()) * 0.5, R = M.half_width();
    // 2. the interval enclosure of the vectors
    const Interval box = priv_zonotope(*this).interval();
    // 3. largest magnitude per coordinate
    const Tensor S = (box.center().abs() + box.half_width()).expand_dims(-1);
    // 4. independent generators
    const Tensor GI = Tensor::concat({GI_.matmul(Mc.matrix_transpose()), R.matmul(S).diag()}, -2);
    // 5. center and generators
    const auto [c, G] = Tensor::zonotope_linear_map(Mc, c_, G_);
    // 6. the image
    return {c, G, GI, E_, id_, detail::Normalized{}};
}

PolyZonotope PolyZonotope::matmul_right(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(M, *this);
    }

    // 1. vectors: x M = M' x for every point x
    if (!tensor_elements()) {
        return linear_map(M.ndim() == 1 ? M.expand_dims(-2) : M.matrix_transpose());
    }
    // 2. X M for every element X
    return aux_elements(*this, M, true);
}

Set PolyZonotope::linear_map_impl(const Tensor &M) const { return linear_map(M); }

// diag(v) * S and -S scale the entries of tensors: no matrix, which would map the elements
Set PolyZonotope::times_impl(const Tensor &factor) const {
    // 1. vectors by the map of the diagonal matrix
    if (!tensor_elements()) {
        return ContSet::times_impl(factor);
    }
    // 2. one number for every entry, or one number each
    const Tensor row = factor.ndim() > 1 ? factor.expand_dims(-2) : factor;
    PolyZonotope S(c_.multiply(factor), G_.multiply(row), GI_.multiply(row), E_, id_,
                   detail::Normalized{});
    return with_shape_of(std::move(S), *this);
}

Set PolyZonotope::uminus_impl() const {
    // 1. vectors by the map of -I
    if (!tensor_elements()) {
        return ContSet::uminus_impl();
    }
    // 2. center and generators negated
    return with_shape_of(PolyZonotope(-c_, -G_, -GI_, E_, id_, detail::Normalized{}), *this);
}

Set PolyZonotope::vectors_impl() const { return with_tensor_shape(*this, {}); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
