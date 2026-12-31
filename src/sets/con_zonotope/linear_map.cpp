// linear_map - the image of a constrained zonotope under a matrix
//
//                    M * cz = {M x | x in cz}
//
// The image is exact: the center and the generators map and the constraints stay, as the factors
// are the same. An interval matrix [M] gives an enclosure: the image of the zonotope without the
// constraints (Zonotope::linear_map), whose new generators no constraint reads.
//
// Syntax:
//           cZres = cz.linear_map(M);
//           cZres = M * cz;
//           cZres = cz.linear_map(I);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           M - matrix (..., m, n)
//           I - an interval matrix: an Interval with bounds (m, n)
//
// Outputs:
//           cZres - the image, of dimension m; for an interval matrix a set that contains it
//
// See also: plus, Zonotope::linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_shaped_product.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// M X, or X M, for every element X of a constrained zonotope of tensors; the factors stay.
ConZonotope aux_shaped(const ConZonotope &cz, const Tensor &M, bool right) {
    const auto [c, shape] = priv_shaped_product(cz, M, cz.c(), false, right);
    const Tensor G = priv_shaped_product(cz, M, cz.generators(), true, right).first;
    return with_tensor_shape(ConZonotope(c, G, cz.factor_polytope()), shape);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::linear_map are wrong.
void aux_check_inputs(const ConZonotope &self, const Tensor &M, bool right) {
    if (self.tensor_elements()) {
        return priv_check_shaped_product(self, M, right);
    }
    if (right) {
        return aux_check_inputs(self, M.matrix_transpose(), false);
    }
    if (!(M.ndim() >= 2 && M.shape().back() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the matrix needs " + std::to_string(self.dim()) +
                      " columns (the dimension of the set), got the shape " +
                      shape_text(M.shape()));
    }
}

/// Raises if an interval matrix is to map a batch; Zonotope::linear_map checks its size.
void aux_check_interval_map(const Tensor &c) {
    if (c.ndim() != 1) {
        CORA_FAIL(Error::not_supported, "an interval matrix maps a single set, not a batch");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope ConZonotope::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, priv_as_matrix(*this, M, false), false);
    }

    // 1. NumPy's matmul with a one-axis v: the axis it runs over is gone
    if (M.ndim() == 1 && priv_has_elements(*this)) {
        return priv_vector_product(*this, M, false,
                                   [this](const Tensor &N) { return linear_map(N); });
    }

    // 2. tensors: M X for every element X, as NumPy's matmul
    if (tensor_elements()) {
        return aux_shaped(*this, M, false);
    }
    // 3. the image
    return priv_affine_image(*this, M, std::nullopt);
}

ConZonotope ConZonotope::matmul_right(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, priv_as_matrix(*this, M, true), true);
    }

    // 1. NumPy's matmul with a one-axis v: the axis it runs over is gone
    if (M.ndim() == 1 && priv_has_elements(*this)) {
        return priv_vector_product(*this, M, true,
                                   [this](const Tensor &N) { return matmul_right(N); });
    }

    // 2. tensors: X M for every element X
    if (tensor_elements()) {
        return aux_shaped(*this, M, true);
    }
    // 3. x M = M' x for every point x
    return priv_affine_image(*this, M.matrix_transpose(), std::nullopt);
}

ConZonotope ConZonotope::linear_map(const Interval &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_interval_map(c_);
    }

    // 1. the zonotope without the constraints
    const Zonotope Z = Zonotope(c_, G_).linear_map(M);
    // 2. the constraints read none of the generators that the radius of M adds
    const int64_t added = Z.nr_generators() - nr_generators(), p = A().shape()[0];
    const Tensor A0 = Tensor::concat({A(), A().zeros_like({p, added})}, -1);
    // 3. the image
    return {Z.center(), Z.generators(), Polytope::equalities(A0, b())};
}

Set ConZonotope::linear_map_impl(const Tensor &M) const {
    // 1. the image
    return linear_map(M);
}

// -cz is (-1) * cz: no matrix is needed
Set ConZonotope::uminus_impl() const {
    // 1. the negated set
    return with_shape_of(ConZonotope(c_ * -1.0, G_ * -1.0, F_), *this);
}

Set ConZonotope::vectors_impl() const { return with_tensor_shape(*this, {}); }

// diag(v) * cz scales the entries of tensors: no matrix, which would map the elements
Set ConZonotope::times_impl(const Tensor &factor) const {
    // 1. vectors by the map of the diagonal matrix
    if (!tensor_elements()) {
        return ContSet::times_impl(factor);
    }
    // 2. one number for every entry, or one number each
    const Tensor c = c_.multiply(factor);
    const Tensor G = G_.multiply(factor.ndim() > 1 ? factor.expand_dims(-2) : factor);
    // 3. the set
    return with_shape_of(ConZonotope(c, G, F_), *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
