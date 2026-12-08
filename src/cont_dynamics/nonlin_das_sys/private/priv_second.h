// priv_second - the type NonlinDASys::Second of NonlinDASys, which several files use
//
// See also: nonlin_das_sys

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/expr.h"

#include <mutex>
#include <vector>

namespace cora::dynamics {

/// The second derivatives (i, j, k) of the rows of f then g, derived by the first call that
/// needs them.
struct NonlinDASys::Second {
    std::once_flag once;
    std::vector<tensor::Expr> H;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
