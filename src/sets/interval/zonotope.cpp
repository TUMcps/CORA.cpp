// zonotope - the zonotope of an interval
//
// The center is the center c of the interval and the generators are diag(r) with r = max(sup - c, c
// - inf), the radius that reaches both ends from the rounded center. The generators of zero radius
// are dropped; for a batch, those of zero radius in every member. An empty interval is
// Error::not_supported, an interval matrix is Error::wrong_value.
//
// Syntax:
//           Z = I.zonotope();
//
// Inputs:
//           I - an interval of dimension n with bounds (batch..., n), with finite bounds
//             (Error::wrong_value)
//
// Outputs:
//           Z - the zonotope with center (batch..., n) and generators (batch..., k, n), k the
//             number of coordinates with a radius
//
// See also: center, Zonotope::interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "global/format.h"
#include "sets/zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The indices of the axes with a radius in some member of a batch.
std::vector<int64_t> aux_axes_with_radius(const Tensor &r) {
    Tensor any_radius = r.detach().not_equal(r.zeros_like(r.shape()));
    while (any_radius.ndim() > 1) {
        any_radius = any_radius.any(0);
    }
    return any_radius.nonzero();
}

/// The zonotope of one interval (n): the generators of its axes directly, no dense n x n diagonal.
Zonotope aux_axis_generators(const Tensor &c, const Tensor &r, const std::vector<int64_t> &axes) {
    const int64_t n = r.shape()[0], k = static_cast<int64_t>(axes.size());
    const std::vector<double> radius = r.data();
    // generator j is the row (k, n) with the radius of the axis axes[j]
    std::vector<double> G(static_cast<size_t>(n * k), 0.0);
    for (int64_t j = 0; j < k; ++j) {
        const int64_t axis = axes[static_cast<size_t>(j)];
        G[static_cast<size_t>(j * n + axis)] = radius[static_cast<size_t>(axis)];
    }
    return Zonotope(c, k == 0 ? r.zeros_like({0, n}) : Tensor::like(r, G, {k, n}));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::zonotope are wrong.
void aux_check_inputs(const Interval &self, int elem_rank, const Tensor &inf) {
    if (!(!self.is_empty())) {
        CORA_FAIL(Error::not_supported, std::string("the empty interval has no zonotope here"));
    }
    if (!(elem_rank == 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the interval must not be an n-d array with n > 1, got the shape " +
                      shape_text(inf.shape()));
    }
    if (!self.is_bounded().all()) {
        CORA_FAIL(Error::wrong_value, std::string("an interval with an infinite bound has no "
                                                  "center, so no zonotope"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Interval::zonotope() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, elem_rank_, inf_);
    }

    // 1. tensors: the zonotope of the vectors, with their shape
    if (tensor_elements()) {
        return with_shape_of(with_tensor_shape(*this, {}).zonotope(), *this);
    }
    // 2. the center
    const Tensor c = center();
    // 3. the radius reaches both ends
    const Tensor r = (sup_ - c).maximum(c - inf_);
    // 4. the axes with a radius
    const std::vector<int64_t> axes = aux_axes_with_radius(r);
    // 5. one interval: the generators of its axes directly
    if (r.ndim() == 1 && !r.requires_grad()) {
        return aux_axis_generators(c, r, axes);
    }
    // 6. the rows of the diagonal at the axes with a radius (the diagonal is symmetric)
    return Zonotope(c, priv_select_generators(r.expand_dims(-1).diag(), axes));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
