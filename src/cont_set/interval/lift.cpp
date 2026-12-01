// lift - a box placed into a higher-dimensional space, as CORA's interval.lift_
//
// For a repeated entry of dims the last one counts, as CORA's assignment.
//
// Syntax:
//           Interval R = I.lift(N, dims);
//
// Inputs:
//           N - dimension of the space, N >= dim
//           dims - the N-dimensional coordinates (0-based) of the dim coordinates of I
//
// Outputs:
//           R - the box with coordinate dims[j] equal to that of I and (-Inf, Inf) elsewhere
//
// See also: project

// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Mark Wetzlinger
// CORA: contSet/@interval/lift_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_embed.h"
#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

#include <limits>

namespace cora {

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
    if (checks.on()) aux_check_inputs(*this, N, dims);

    if (is_empty())
        CORA_FAIL(Error::not_supported, "lift: the operation is not supported for empty intervals");
    const double kInf = std::numeric_limits<double>::infinity();
    return priv_embed(*this, N, dims, -kInf, kInf);
}

Set Interval::lift_impl(int64_t N, const std::vector<int64_t> &proj) const { return lift(N, proj); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
