// priv_bounds - a helper of the functions of Expr that several files share
//
// See also: priv_bounds.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_bounds.h"

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

/// The host bounds of a range, for a decision on the values.
std::pair<std::vector<double>, std::vector<double>> priv_bounds(const Range &a) {
    return {a.lo.data(), a.hi.data()};
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
