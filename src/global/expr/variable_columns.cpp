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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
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

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

std::vector<Tensor> variable_columns(const Tensor &X) {
    // 1. the variables as rows
    const Tensor rows = X.matrix_transpose();
    // 2. the columns
    std::vector<Tensor> out;
    // 3. room for them
    out.reserve(std::size_t(X.shape()[0]));
    // 4. each variable is a column
    for (int64_t i = 0; i < X.shape()[0]; ++i) {
        out.push_back(rows.slice(-1, i, i + 1));
    }
    // 5. result
    return out;
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
