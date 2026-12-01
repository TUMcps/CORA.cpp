// eval_matrix - the eval_matrix of Expr
//
// Syntax:
//           res = Expr::eval_matrix(exprs, first, rows, cols, x, like);
//
// Inputs:
//           exprs - a std::vector<Expr>
//           first - a std::size_t
//           rows - a int64_t
//           cols - a int64_t
//           x - a std::vector<Tensor>
//           like - a Tensor
//
// Outputs:
//           res - a Tensor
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

Tensor Expr::eval_matrix(const std::vector<Expr> &exprs, std::size_t first, int64_t rows,
                         int64_t cols, const std::vector<Tensor> &x, const Tensor &like) {
    // an empty matrix has no entries to evaluate
    if (rows == 0 || cols == 0) return like.zeros_like({rows, cols});
    const auto begin = exprs.begin() + std::ptrdiff_t(first);
    const std::vector<Expr> part(begin, begin + std::ptrdiff_t(rows * cols));
    std::vector<Expr> nonzero;
    for (const Expr &e : part)
        if (!e.is_zero()) nonzero.push_back(e);
    // every entry a (1, 1) tensor, the zeros made like the point
    const std::vector<Tensor> values = Expr::eval_tensor(nonzero, x);
    const Tensor zero = like.zeros_like({1, 1});
    std::vector<Tensor> row_tensors;
    std::size_t next = 0;
    for (int64_t i = 0; i < rows; ++i) {
        std::vector<Tensor> row;
        row.reserve(std::size_t(cols));
        for (int64_t j = 0; j < cols; ++j)
            row.push_back(part[std::size_t(i * cols + j)].is_zero() ? zero : values[next++]);
        row_tensors.push_back(Tensor::concat(row, -1));
    }
    return Tensor::concat(row_tensors, -2);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
