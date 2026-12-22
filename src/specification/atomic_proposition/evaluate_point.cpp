// evaluate_point - whether an atomic proposition holds at a state
//
// True if the proposition can hold in loc and the dimensions dims of x lie in its set, by the set's
// contains at the default tolerance. A dimension beyond x is Error::dimension_mismatch, a
// state that is NaN or infinite in them Error::reach_set_explosion.
//
// Syntax:
//           bool res = ap.evaluate_point(x);
//           bool res = ap.evaluate_point(x, loc);
//
// Inputs:
//           x - a state (n)
//           loc - the location; optional, default: 0
//
// Outputs:
//           res - whether the proposition holds at x in loc
//
// See also: contains_loc, can_be_true

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/atomicProposition.m:evaluatePoint
// CORALean: Specification/AtomicProposition/Operations/EvaluatePoint.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/atomic_proposition.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of AtomicProposition::evaluate_point is wrong.
void aux_check_inputs(const Tensor &x, const std::vector<int64_t> &dims) {
    const int64_t n = x.ndim() == 1 ? x.shape()[0] : -1;
    if (!(n >= 0 && std::all_of(dims.begin(), dims.end(), [n](int64_t i) { return i < n; }))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("the state must be a vector with every dimension"));
    }
}

/// Raises if the state of a trace is not finite.
void aux_check_state(const Tensor &y) {
    if (!sets::priv_all_finite(y)) {
        CORA_FAIL(Error::reach_set_explosion,
                  "the state has NaN or infinite entries, so the proposition has no answer on it");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool AtomicProposition::evaluate_point(const Tensor &x, int64_t loc) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x, dims_);
    }

    // 1. the dimensions of x, which must be finite: a NaN has no answer
    const Tensor y = x.take(dims_, 0);
    aux_check_state(y);
    // 2. in the location, and the dimensions of x in the set
    return contains_loc(loc) && set_->contains(y).all();
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
