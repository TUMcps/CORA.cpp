// priv_validate_points - a helper of the functions of NonlinDASys that several files share
//
// See also: priv_validate_points.cpp

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"

namespace cora::dynamics {

/// The checks of the points of an evaluation: the columns x, y and the inputs u.
void priv_validate_points(const char *op, const Tensor &x, const Tensor &y, const Tensor &u,
                          int64_t n, int64_t p, int64_t m, int64_t columns);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
