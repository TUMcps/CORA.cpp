// eval - the eval of Expr
//
// Syntax:
//           res = E.eval(x);
//
// Inputs:
//           x - a std::vector<double>
//
// Outputs:
//           res - a CORA_FROM_NUMBERS double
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

// The value at a point, from one-element tensors.
CORA_FROM_NUMBERS double Expr::eval(const std::vector<double> &x) const {
    std::vector<Tensor> tensors;
    tensors.reserve(x.size());
    for (const double v : x) tensors.push_back(Tensor::from_data({v}, {1, 1}));
    return eval_tensor(tensors).data()[0];
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
