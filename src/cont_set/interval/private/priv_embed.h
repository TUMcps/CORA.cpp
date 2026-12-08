// priv_embed - an interval placed into the coordinates of a higher-dimensional space
//
// Syntax:
//           Interval R = priv_embed(I, N, dims, lower, upper);
//
// Inputs:
//           I - an interval of dimension m (m rows)
//           N - the dimension of the space
//           dims - the coordinate of each of the m rows, in [0, N) (the shapes are not checked)
//           lower - the lower bound of the coordinates that I does not occupy
//           upper - the upper bound of the coordinates that I does not occupy
//
// Outputs:
//           R - the interval in N dimensions; for a repeated entry of dims the last one counts
//
// See also: lift, project_high_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

#include <cstdint>
#include <vector>

namespace cora::sets {

Interval priv_embed(const Interval &I, int64_t N, const std::vector<int64_t> &dims, double lower,
                    double upper);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
