// priv_second - the type NonlinDASys::Second of NonlinDASys, which several files use
//
// See also: nonlin_das_sys

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/expr.h"

#include <memory>
#include <mutex>
#include <vector>

namespace cora::dynamics {

/// The second derivatives (i, j, k) of the rows of f then g, derived by the first call that
/// needs them.
struct NonlinDASys::Second {
    std::once_flag once;
    std::vector<tensor::Expr> H;
    std::once_flag once_stacked;
    std::shared_ptr<const NonlinearSys> stacked; ///< (f, g) over (x, y) and u
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
