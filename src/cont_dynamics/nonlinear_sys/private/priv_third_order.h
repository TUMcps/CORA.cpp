// priv_third_order - the type NonlinearSys::ThirdOrder of NonlinearSys, which several files use
//
// See also: nonlinear_sys

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   10-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"

#include <mutex>
#include <vector>

namespace cora::dynamics {

/// The third derivatives (i, j, k, l), derived by the first call that needs them.
struct NonlinearSys::ThirdOrder {
    std::once_flag once;
    std::vector<tensor::Expr> T;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
