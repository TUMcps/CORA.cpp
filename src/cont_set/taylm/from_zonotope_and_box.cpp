// from_zonotope_and_box - the from_zonotope_and_box of Taylm
//
// Syntax:
//           res = Taylm::from_zonotope_and_box(Z, U);
//           res = Taylm::from_zonotope_and_box(Z, U, max_order);
//
// Inputs:
//           Z - a Zonotope
//           U - an Interval
//           max_order - a int
//
// Outputs:
//           res - a std::vector<Taylm>
//
// See also: taylm

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Taylm, split from taylm.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/taylm/taylm.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::vector<Taylm> Taylm::from_zonotope_and_box(const Zonotope &Z, const Interval &U,
                                                int max_order) {
    // check inputs
    InputChecks checks;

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
