// project_high_dim - an interval placed into a larger space, with the other coordinates at 0
//
// Coordinate j of I becomes coordinate proj[j] of the result, all other coordinates are [0, 0]. For
// a repeated entry of proj the last one counts. The empty interval gives the empty interval of
// dimension N. N below the dimension of I, a wrong number of entries of proj or an entry outside
// [0, N) are Error::wrong_value.
//
// Syntax:
//           R = I.project_high_dim(N, proj);
//
// Inputs:
//           I - an interval of dimension n with bounds (batch..., n)
//           N - the dimension of the space, N >= n
//           proj - the coordinates (0-based) in the new space of the n coordinates of I
//
// Outputs:
//           R - the interval of dimension N with bounds (batch..., N)
//
// See also: lift, project

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/projectHighDim_.m
// CORA: contSet/@contSet/projectHighDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_embed.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::project_high_dim are wrong.
void aux_check_inputs(const Interval &self, int64_t N, const std::vector<int64_t> &proj) {
    detail::check_project_high_dim(self.dim(), N, proj);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::project_high_dim(int64_t N, const std::vector<int64_t> &proj) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, N, proj);
    }

    // 1. lifted
    return project_high_dim_impl(N, proj).as<Interval>();
}

Set Interval::project_high_dim_impl(int64_t N, const std::vector<int64_t> &proj) const {
    // 1. empty
    if (is_empty()) {
        return Interval::empty(N);
    }
    // 2. the embedded interval
    return priv_embed(*this, N, proj, 0.0, 0.0);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
