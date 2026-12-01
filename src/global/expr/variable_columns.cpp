// variable_columns - the variable_columns of Expr
//
// Syntax:
//           res = variable_columns(X);
//
// Inputs:
//           X - a Tensor
//
// Outputs:
//           res - a std::vector<Tensor>
//
// See also: expr

// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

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

namespace cora {


// ===========================================  MAIN  =========================================== //

std::vector<Tensor> variable_columns(const Tensor &X) {
    const Tensor rows = X.matrix_transpose();
    std::vector<Tensor> out;
    out.reserve(std::size_t(X.shape()[0]));
    for (int64_t i = 0; i < X.shape()[0]; ++i) out.push_back(rows.slice(-1, i, i + 1));
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
