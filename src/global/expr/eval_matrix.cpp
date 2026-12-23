// eval_matrix - the matrix of the values of expressions at a point
//
// The expressions from index first on, rows * cols of them, are the entries of the matrix row by
// row. An entry that is the constant 0 stays 0 without an evaluation; the others are evaluated in
// one pass (eval_tensor), so a shared subexpression is evaluated once. The point must give (1, 1)
// tensors, so that the entries join to the matrix. An empty matrix is zeros of its shape.
//
// Syntax:
//           M = Expr::eval_matrix(fs, first, rows, cols, x, like);
//
// Inputs:
//           fs - a list of expressions, at least first + rows * cols of them
//           first - the index of the expression of the entry (0, 0)
//           rows - the number of rows
//           cols - the number of columns
//           x - the point, one tensor (1, 1) per variable
//           like - a tensor (...) that gives backend, device and dtype of the zeros
//
// Outputs:
//           M - the values (rows, cols)
//
// See also: eval_tensor, enclose_nonzero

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
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::tensor {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The entries of the matrix that start at first, row-major.
std::vector<Expr> aux_entries(const std::vector<Expr> &exprs, std::size_t first, int64_t count) {
    const auto begin = exprs.begin() + std::ptrdiff_t(first);
    return std::vector<Expr>(begin, begin + std::ptrdiff_t(count));
}

// The entries that are not zero.
std::vector<Expr> aux_nonzero(const std::vector<Expr> &part) {
    std::vector<Expr> nonzero;
    for (const Expr &e : part) {
        if (!e.is_zero()) {
            nonzero.push_back(e);
        }
    }
    return nonzero;
}

// The rows as tensors: the values of the nonzero entries in order, zero for the others.
std::vector<Tensor> aux_row_tensors(const std::vector<Expr> &part,
                                    const std::vector<Tensor> &values, const Tensor &zero,
                                    int64_t rows, int64_t cols) {
    std::vector<Tensor> row_tensors;
    std::size_t next = 0;
    for (int64_t i = 0; i < rows; ++i) {
        std::vector<Tensor> row;
        row.reserve(std::size_t(cols));
        for (int64_t j = 0; j < cols; ++j) {
            row.push_back(part[std::size_t(i * cols + j)].is_zero() ? zero : values[next++]);
        }
        row_tensors.push_back(Tensor::concat(row, -1));
    }
    return row_tensors;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Expr::eval_matrix(const std::vector<Expr> &exprs, std::size_t first, int64_t rows,
                         int64_t cols, const std::vector<Tensor> &x, const Tensor &like) {
    // 1. an empty matrix has no entries to evaluate
    if (rows == 0 || cols == 0) {
        return like.zeros_like({rows, cols});
    }
    // 2. the entries of the matrix
    const std::vector<Expr> part = aux_entries(exprs, first, rows * cols);
    // 3. every nonzero entry a (1, 1) tensor
    const std::vector<Tensor> values = Expr::eval_tensor(aux_nonzero(part), x);
    // 4. the zeros made like the point
    const Tensor zero = like.zeros_like({1, 1});
    // 5. the rows
    const std::vector<Tensor> row_tensors = aux_row_tensors(part, values, zero, rows, cols);
    // 6. the rows below each other
    return Tensor::concat(row_tensors, -2);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
