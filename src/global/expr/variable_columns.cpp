// variable_columns - the rows of a matrix of points as the columns eval_tensor takes
//
// Row i of X holds variable i at N points; the result has one tensor (N, 1) per row, in the order
// of the rows. The input must be one matrix (n, N), not a batch.
//
// Syntax:
//           x = variable_columns(X);
//
// Inputs:
//           X - the points, one row per variable (n, N)
//
// Outputs:
//           x - n tensors (N, 1), the i-th the variable i at the N points
//
// See also: eval_tensor

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp
// CORA.cpp: coracpp/expr/build

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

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
