// lift - an interval placed into a higher-dimensional space
//
// Coordinate j of I becomes coordinate dims[j] of the result; all other coordinates are free,
// (-Inf, Inf). For a repeated entry of dims the last one counts. An empty interval is refused
// (Error::not_supported); N below the dimension of I, a wrong number of entries of dims or an entry
// outside [0, N) are Error::wrong_value.
//
// Syntax:
//           R = I.lift(N, dims);
//
// Inputs:
//           I - an interval of dimension n with bounds (batch..., n)
//           N - the dimension of the space, N >= n
//           dims - the coordinates (0-based) in the new space of the n coordinates of I
//
// Outputs:
//           R - the interval of dimension N with bounds (batch..., N)
//
// See also: project, project_high_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Mark Wetzlinger
// CORA: contSet/@interval/lift_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_embed.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <limits>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::lift are wrong.
void aux_check_inputs(const Interval &self, int64_t N, const std::vector<int64_t> &dims) {
    detail::check_project_high_dim(self.dim(), N, dims, "lift");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::lift(int64_t N, const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, N, dims);
    }

    // 1. empty
    if (is_empty()) {
        CORA_FAIL(Error::not_supported, "lift: the operation is not supported for empty intervals");
    }
    // 2. infinity
    const double kInf = std::numeric_limits<double>::infinity();
    // 3. the free dimensions
    return priv_embed(*this, N, dims, -kInf, kInf);
}

Set Interval::lift_impl(int64_t N, const std::vector<int64_t> &proj) const { return lift(N, proj); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
