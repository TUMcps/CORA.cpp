// eval - the value of an expression at a point
//
// The variables take the numbers of x, each as a tensor (1, 1) on the current backend (float64),
// and the expression is evaluated as eval_tensor does. A variable that x does not give raises
// Error::wrong_value.
//
// Syntax:
//           v = f.eval(x);
//
// Inputs:
//           f - an expression
//           x - the point, one number per variable
//
// Outputs:
//           v - the value of f at x
//
// See also: eval_tensor, enclose

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp
// CORA.cpp: coracpp/expr/evalPoint

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <vector>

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
