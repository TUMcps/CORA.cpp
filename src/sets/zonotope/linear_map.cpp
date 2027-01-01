// linear_map - the linear map of a zonotope by a matrix or an interval matrix
//
// Syntax:
//           Zres = Z.linear_map(M);
//           Zres = Z.linear_map(I);
//
// Inputs:
//           Z - a zonotope of dimension n
//           M - the matrix (..., m, n)
//           I - an interval matrix: an Interval with bounds (..., m, n)
//
// Outputs:
//           Zres - M Z, exactly; for an interval matrix a zonotope that contains {A x | A in I, x
//             in Z}
//
// See also: plus, linear_combination, Interval::linear_map
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of linear systems with
//        uncertain parameters and inputs", 46th IEEE CDC, 2007, pp. 726-732, Thm. 4 (the
//        interval matrix times a zonotope).

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_shaped_product.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Tensors -----------------------------------------------------------------------------------------

/// M X, or X M, for every element X of a zonotope of tensors.
Zonotope aux_shaped(const Zonotope &Z, const Tensor &M, bool right) {
    const auto [c, shape] = priv_shaped_product(Z, M, Z.center(), false, right);
    const Tensor G = priv_shaped_product(Z, M, Z.generators(), true, right).first;
    return priv_keep_ids(with_tensor_shape(Zonotope(c, G), shape), Z);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises for a matrix zonotope.
void aux_require_vectors(int64_t elem_rank) {
    if (elem_rank == 2) {
        CORA_FAIL(Error::not_supported, std::string("not for a matrix zonotope"));
    }
}

/// Raises if the inputs of Zonotope::linear_map are wrong.
void aux_check_inputs(const Zonotope &self, int64_t elem_rank, const Tensor &c, const Tensor &M) {
    if (self.tensor_elements()) {
        return priv_check_shaped_product(self, M, false);
    }
    const int64_t inner = elem_rank == 1 ? self.dim() : c.size(-2);
    if (!(M.shape().size() >= 2 && M.shape().back() == inner)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the matrix needs " + std::to_string(inner) +
                      " columns (the rows of the elements of Z), got the shape " +
                      shape_text(M.shape()));
    }
    if (!(elem_rank <= 2)) {
        CORA_FAIL(Error::not_supported, std::string("elements of rank 1 or 2 only"));
    }
}

/// Raises if the inputs of Zonotope::matmul_right are wrong.
void aux_check_inputs(const Tensor &M, const Zonotope &self, const Tensor &c, int64_t elem_rank) {
    if (self.tensor_elements()) {
        return priv_check_shaped_product(self, M, true);
    }
    if (!(M.shape().size() >= 2 && M.size(-2) == c.size(-1) && elem_rank <= 2)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the matrix needs " + std::to_string(c.size(-1)) +
                      " rows (the last element dim of Z), got the shape " + shape_text(M.shape()));
    }
}

/// Raises if the inputs of Zonotope::linear_map are wrong.
void aux_check_inputs(const Zonotope &self, int64_t elem_rank, const Interval &I) {
    if (!(elem_rank == 1)) {
        CORA_FAIL(Error::not_supported, std::string("an interval matrix maps a vector zonotope"));
    }
    if (!(I.elem_rank() == 2 && I.inf().shape().back() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the interval matrix needs " +
                                                 std::to_string(self.dim()) +
                                                 " columns (the dimension of Z), got the shape " +
                                                 shape_text(I.inf().shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, elem_rank_, c_, priv_as_matrix(*this, M, false));
    }

    // 1. NumPy's matmul with a one-axis v: the axis it runs over is gone
    if (M.ndim() == 1 && priv_has_elements(*this)) {
        return priv_vector_product(*this, M, false,
                                   [this](const Tensor &N) { return linear_map(N); });
    }

    // 2. matrix zonotope: M X for every matrix X, the plain products, the batch dims of M broadcast
    if (elem_rank_ == 2) {
        return priv_keep_ids({2, M.matmul(c_), M.expand_dims(-3).matmul(G_)}, *this);
    }
    // 3. tensors: M X for every element X, as NumPy's matmul
    if (tensor_elements()) {
        return aux_shaped(*this, M, false);
    }
    // 4. center and generators mapped
    auto [c, G] = Tensor::zonotope_linear_map(M, c_, G_);
    // 5. zonotope: the generators keep their identifiers
    return priv_keep_ids({std::move(c), std::move(G)}, *this);
}

Zonotope Zonotope::matmul_right(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(priv_as_matrix(*this, M, true), *this, c_, elem_rank_);
    }

    // 1. NumPy's matmul with a one-axis v: the axis it runs over is gone
    if (M.ndim() == 1 && priv_has_elements(*this)) {
        return priv_vector_product(*this, M, true,
                                   [this](const Tensor &N) { return matmul_right(N); });
    }

    // 2. matrix zonotope: X M for every matrix X
    if (elem_rank_ == 2) {
        return priv_keep_ids({2, c_.matmul(M), G_.matmul(M.expand_dims(-3))}, *this);
    }
    // 3. tensors: X M for every element X
    if (tensor_elements()) {
        return aux_shaped(*this, M, true);
    }
    // 4. x M = M' x for every point x
    auto [c, G] = Tensor::zonotope_linear_map(M.matrix_transpose(), c_, G_);
    // 5. zonotope: the generators keep their identifiers
    return priv_keep_ids({std::move(c), std::move(G)}, *this);
}

Zonotope Zonotope::linear_map(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, elem_rank_, I);
    }

    // 1. the center matrix maps Z; the radius adds one axis-aligned generator per dimension
    auto [c, G] = Tensor::zonotope_interval_map(I.inf(), I.sup(), c_, G_);
    // 2. zonotope: the first generators keep their identifiers, those of the box are new
    return priv_lead_ids({std::move(c), std::move(G)}, *this);
}

Set Zonotope::linear_map_impl(const Tensor &M) const { return linear_map(M); }

// diag(v) * Z and -Z scale the entries of tensors: no matrix, which would map the elements
Set Zonotope::times_impl(const Tensor &factor) const {
    // 1. a matrix zonotope is refused
    aux_require_vectors(elem_rank_);

    // 2. vectors by the map of the diagonal matrix
    if (!tensor_elements()) {
        return ContSet::times_impl(factor);
    }
    // 3. one number for every entry, or one number each
    const Tensor c = c_.multiply(factor);
    const Tensor G = G_.multiply(factor.ndim() > 1 ? factor.expand_dims(-2) : factor);
    // 4. the set
    return with_shape_of(priv_keep_ids({elem_rank_, c, G}, *this), *this);
}

Set Zonotope::enlarge_impl(const Tensor &factor) const {
    // 1. a matrix zonotope is refused
    aux_require_vectors(elem_rank_);

    // 2. the generic enlargement about the center
    return ContSet::enlarge_impl(factor);
}

Set Zonotope::uminus_impl() const {
    // 1. vectors by the map of -I
    if (!tensor_elements()) {
        return ContSet::uminus_impl();
    }
    // 2. center and generators negated
    return -*this;
}

Set Zonotope::vectors_impl() const { return with_tensor_shape(*this, {}); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
