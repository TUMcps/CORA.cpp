// capsule - a capsule that contains an interval
//
// The segment runs along a widest edge through the center; the ball covers the half-widths of the
// other edges, so its radius is their Euclidean norm.
//
// Syntax:
//           C = I.capsule();
//
// Inputs:
//           I - an interval of dimension n with bounds (batch..., n); empty (Error::empty_set) or
//             an interval matrix (Error::not_supported) or with an infinite bound
//             (Error::wrong_value) is refused
//
// Outputs:
//           C - the capsule with the center of I, the half-width of the first widest edge as
//             generator (batch..., n) along that axis, and the norm of the other half-widths as
//             radius (batch...)
//
// See also: zonotope, Capsule::Capsule

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/capsule.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::capsule are wrong.
void aux_check_inputs(const Interval &I) {
    if (!(!I.is_empty())) {
        CORA_FAIL(Error::empty_set, std::string("Capsule: the interval is empty"));
    }
    if (!(I.elem_rank() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("Capsule: the interval must be a vector, not an interval matrix"));
    }
    if (!I.is_bounded().all()) {
        CORA_FAIL(Error::wrong_value,
                  std::string(
                      "Capsule: an interval with an infinite bound has no center, so no capsule"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Capsule Interval::capsule() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. half widths of the interval, as a column
    const Tensor rad = half_width().expand_dims(-1);
    // 2. dimension
    const int64_t n = rad.shape()[rad.ndim() - 2];
    // 3. the first widest edge: one-hot over the rows
    const Tensor widest = rad.argmax(static_cast<int>(rad.ndim()) - 2, true);
    // 4. the axis of the capsule: the widest edge
    const Tensor on_axis = rad.arange_like(n).reshape({n, 1}).equal(widest);
    // 5. the other edges
    const Tensor others =
        rad.multiply(on_axis.multiply(rad.ones_like()).negative().add(rad.ones_like()));
    // 6. generator: along the widest edge
    const Tensor g = rad.multiply(on_axis).squeeze(-1);
    // 7. radius: the norm of the other edges
    const Tensor r = others.vector_norm(Tensor::Norm::two, -2, true).squeeze(-1).squeeze(-1);
    // 8. capsule: at the center of the interval
    return Capsule(center(), g, r);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
