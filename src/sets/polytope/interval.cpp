// interval - the tightest interval enclosure of a polytope
//
// A vertex polytope takes the least and the largest value of its vertices (also for a batch); a
// halfspace polytope solves two linear programs per dimension (not a batch). The empty set gives
// the empty interval.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           I = P.interval();
//
// Inputs:
//           P - polytope of dimension n
//
// Outputs:
//           I - the least and the largest value of every coordinate, which may be infinite
//
// See also: box, Polytope::center

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff, Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/interval.m
// CORA: contSet/@polytope/private/priv_box_H.m
// CORA: contSet/@polytope/private/priv_box_V.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/polytope/private/priv.h"

#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Polytope::interval_impl() const {
    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    // 2. dimension
    const int64_t n = dim();
    // 3. the vertices
    if (is_v_rep()) {
        if (V_.size(-2) == 0) {
            return Interval::empty(n);
        }
        return {V_.min(-2), V_.max(-2)};
    }
    // 4. the bounds of the halfspaces
    const auto bounds = priv_box_bounds(priv_host_h(constraints()));
    // 5. no point: empty
    if (!bounds) {
        return Interval::empty(n);
    }
    // 6. the interval
    return {priv_vector_tensor(A_, bounds->first), priv_vector_tensor(A_, bounds->second)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
