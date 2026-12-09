// interval - the tightest interval enclosure of a polytope
//
// A vertex polytope takes the least and the largest value of its vertices (also for a batch); a
// halfspace polytope solves two linear programs per dimension (not a batch). The empty set gives
// the empty interval.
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
// See also: interval, Polytope::center

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"

#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Polytope::interval_impl() const {
    // 1. dimension
    const int64_t n = dim();
    // 2. the vertices
    if (is_v_rep()) {
        if (V_.size(-2) == 0) {
            return Interval::empty(n);
        }
        return {V_.min(-2), V_.max(-2)};
    }
    // 3. the bounds of the halfspaces
    const auto bounds = priv_box_bounds(priv_host_h(constraints()));
    // 4. no point: empty
    if (!bounds) {
        return Interval::empty(n);
    }
    // 5. the interval
    return {priv_vector_tensor(A_, bounds->first), priv_vector_tensor(A_, bounds->second)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
