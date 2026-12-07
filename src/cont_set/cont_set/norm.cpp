// norm - an upper bound on the norm of the points of a set, as CORA's contSet.norm
//
// Which types and modes a class offers is its own (a box ignores the method). Error::noops for a
// class without it.
//
// Syntax:
//           val = S.norm();
//           val = S.norm(type);
//           val = S.norm(type, method);
//
// Inputs:
//           S - set
//           type - one, two (default), inf or fro; method - "ub" (default), "exact" or "ub_convex"
//
// Outputs:
//           val - the bound, (...); -Inf for the empty set
//
// See also: Interval::norm, Zonotope::norm

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/norm.m
// CORA: contSet/@contSet/norm_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_noops.h"
#include "cora/cont_set/cont_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::norm are wrong.
void aux_check_inputs(const std::string &method) {
    if (!(method == "exact" || method == "ub" || method == "ub_convex")) {
        CORA_FAIL(Error::wrong_value,
                  "norm: the method must be 'exact', 'ub' or 'ub_convex', got '" + method + "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ContSet::norm(Tensor::Norm type, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return norm_impl(type, method);
}

Tensor ContSet::norm_impl(Tensor::Norm, const std::string &) const { priv_noops("norm", *this); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
