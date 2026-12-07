// project_high_dim - a box placed into a larger space, as CORA's interval.projectHighDim_
//
// For a repeated entry of proj the last one counts; the empty interval stays empty.
//
// Syntax:
//           Interval R = I.project_high_dim(N, proj);
//
// Inputs:
//           N - dimension of the space, N >= dim
//           proj - the N-dimensional coordinates (0-based) of the dim coordinates of I
//
// Outputs:
//           R - the box with coordinate proj[j] equal to that of I and [0, 0] elsewhere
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
#include "cora/cont_set/interval/interval.h"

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
    // 2. the embedded box
    return priv_embed(*this, N, proj, 0.0, 0.0);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
