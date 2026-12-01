// priv_third_order - the type NonlinearSys::ThirdOrder of NonlinearSys, which several files use
//
// See also: nonlinear_sys

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   10-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"

namespace cora {

/// The third derivatives (i, j, k, l), derived by the first call that needs them.
struct NonlinearSys::ThirdOrder {
    std::once_flag once;
    std::vector<Expr> T;
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
