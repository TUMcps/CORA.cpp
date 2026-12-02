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
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Taylm, split from taylm.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/taylm/taylm.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

std::vector<Taylm> Taylm::from_zonotope_and_box(const Zonotope &Z, const Interval &U,
                                                int max_order) {
    // check inputs
    InputChecks checks;

    std::vector<Taylm> x = from_zonotope(Z, max_order), u = from_interval(U, max_order);
    // the state keeps the first variables, the input the last ones
    const int64_t p = x.front().vars_, m = u.front().vars_;
    std::vector<Taylm> out;
    out.reserve(x.size() + u.size());
    for (const Taylm &t : x) out.push_back(t.embedded(0, m));
    for (const Taylm &t : u) out.push_back(t.embedded(p, 0));
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
