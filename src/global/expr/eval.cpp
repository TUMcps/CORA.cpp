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

// The value at a point, from one-element tensors.
CORA_FROM_NUMBERS double Expr::eval(const std::vector<double> &x) const {
    // 1. the point as one-entry tensors
    std::vector<Tensor> tensors;
    // 2. room for them
    tensors.reserve(x.size());
    // 3. each value
    for (const double v : x) {
        tensors.push_back(Tensor::from_data({v}, {1, 1}));
    }
    // 4. evaluate and read the one entry
    return eval_tensor(tensors).data()[0];
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
