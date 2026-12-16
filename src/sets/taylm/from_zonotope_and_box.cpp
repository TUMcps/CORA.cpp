// from_zonotope_and_box - the Taylor models of a state zonotope and an input interval
//
// The models of the coordinates of Z followed by those of the coordinates of U, all over the same
// p + m variables: the state keeps the first p, the input the last m. These are the arguments of a
// flow f(x, u).
//
// Syntax:
//           x = Taylm::from_zonotope_and_box(Z, U);
//           x = Taylm::from_zonotope_and_box(Z, U, max_order);
//
// Inputs:
//           Z - a zonotope of dimension n with p generators, not a batch
//           U - a bounded interval of dimension m, not empty and not a batch
//           max_order - the highest degree of the polynomial part, at least 1 (Error::wrong_value
//             otherwise); optional, default 6
//
// Outputs:
//           x - the n + m models over the p + m variables, a list
//
// See also: from_zonotope, from_interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Taylm, split from taylm.cpp
// CORA.cpp: coracpp/taylm/from_sets

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input box of Taylm::from_zonotope_and_box is not one bounded interval.
void aux_check_inputs(const Interval &U) {
    if (!(U.is_bounded().all() && !U.is_empty() && U.elem_rank() == 1 && U.inf().ndim() == 1)) {
        CORA_FAIL(Error::wrong_value, std::string("the input box must be one bounded interval"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Taylm> Taylm::from_zonotope_and_box(const Zonotope &Z, const Interval &U,
                                                int max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(U);
    }

    // 1. the models of the state and of the input
    std::vector<Taylm> x = from_zonotope(Z, max_order), u = from_interval(U, max_order);
    // 2. the state keeps the first variables, the input the last ones
    const int64_t p = x.front().vars_, m = u.front().vars_;
    // 3. the models
    std::vector<Taylm> out;
    // 4. room for both
    out.reserve(x.size() + u.size());
    // 5. the state models, with room for the input variables
    for (const Taylm &t : x) {
        out.push_back(t.embedded(0, m));
    }
    // 6. the input models, with room for the state variables
    for (const Taylm &t : u) {
        out.push_back(t.embedded(p, 0));
    }
    // 7. the models of both
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
