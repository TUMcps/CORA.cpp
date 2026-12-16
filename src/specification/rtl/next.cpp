// next - a formula of reachset temporal logic shifted by a number of steps
//
// X[a] chi holds of a sequence of reachable sets if chi holds of the sequence a steps later ([1],
// Def. 2): a whole a starts at the set of time point a, a + 1/2 at the set over the step from a
// to a + 1. Raises Error::wrong_value for an a that is negative, not finite, or no multiple of
// 1/2 (up to numerics::kStepMultiple).
//
// Syntax:
//           psi = chi.next(a);
//
// Inputs:
//           chi - a formula
//           a - the shift in steps, a non-negative multiple of 1/2
//
// Outputs:
//           psi - the shifted formula
//
// See also: rtl.h, stl2rtl
//
// References:
//    [1] H. Roehm et al. "STL Model Checking of Continuous and Hybrid Systems", ATVA 2016.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@rtl/next.m
// CORALean: Specification/Rtl/Operations/Basic.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/specification/rtl.h"
#include "specification/rtl/private/priv_rtl_node.h"

#include <cmath>
#include <memory>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the shift is negative, not finite or no multiple of 1/2.
void aux_check_inputs(double a) {
    const double halves = 2.0 * a;
    if (!(std::isfinite(a) && a >= 0 &&
          std::abs(halves - std::round(halves)) <= numerics::kStepMultiple)) {
        CORA_FAIL(Error::wrong_value,
                  "the shift must be a non-negative multiple of 0.5, got " + std::to_string(a));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Rtl Rtl::next(double a) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(a);
    }

    // 1. the node of the shift, with its operand
    auto node = std::make_shared<Node>();
    node->kind = RtlKind::next;
    node->l = node_;
    // 2. the shift in steps
    node->time = a;
    // 3. the shifted formula
    return Rtl(std::shared_ptr<const Node>(node));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
