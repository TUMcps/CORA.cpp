// semidef_variables - the variables of a semidefinite program as affine matrices
//
// An affine matrix e(x) = E_0 + sum_i x_i E_i is the tensor (n + 1, r, s) of its coefficients.
// Every call takes the next entries of x: a symmetric matrix its lower triangle row by row, a
// matrix its entries row by row.
//
// Syntax:
//           SemidefVariables v(like, n);
//           Tensor P = v.symmetric(k);
//           Tensor Y = v.matrix(r, s);
//           Tensor t = v.scalar();
//           Tensor M = v.constant(M0);
//           SemidefProg p = v.minimize(t, {{P}, {F, w}});
//           Tensor P_star = SemidefVariables::value(P, result);
//           Tensor F = block_matrix({{P, Y}, {Y.matrix_transpose(), M}});
//
// Inputs:
//           like - a tensor whose data type, device and backend the variables take
//           n - the number of variables
//           k - the size of a symmetric matrix
//           r - rows
//           s - columns
//           M0 - a constant matrix (r, s)
//           result - the answer of semidefprog
//
// Outputs:
//           P - an affine matrix, as Y, t, M and F
//           p - the program of a scalar expression and blocks, w the weight of a log det term
//           P_star - its value (k, k)
//
// See also: semidefprog

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/global/semidefprog

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The entries (n + 1, r, s) of the matrix whose entry k is the variable of[k] of n.
std::vector<double> aux_units(const std::vector<int64_t> &of, int64_t n, int64_t size) {
    std::vector<double> data(std::size_t((n + 1) * size), 0.0);
    for (std::size_t k = 0; k < of.size(); ++k) {
        if (of[k] >= n) {
            CORA_FAIL(Error::wrong_value,
                      std::string("more variables are taken than the program has"));
        }
        data[std::size_t((of[k] + 1) * size) + k] = 1.0;
    }
    return data;
}

} // namespace


// ===========================================  MAIN  =========================================== //

SemidefVariables::SemidefVariables(const Tensor &like, int64_t n) : like_(like), n_(n) {}

Tensor SemidefVariables::place(const std::vector<int64_t> &of, int64_t r, int64_t s) const {
    // 1. a 1 per entry, in the matrix of its variable
    return Tensor::like(like_, aux_units(of, n_, r * s), {n_ + 1, r, s});
}

Tensor SemidefVariables::symmetric(int64_t k) {
    // 1. the variable of each entry
    std::vector<int64_t> of(std::size_t(k * k));
    // 2. one per entry of the lower triangle
    for (int64_t i = 0; i < k; ++i) {
        for (int64_t j = 0; j <= i; ++j) {
            of[std::size_t(i * k + j)] = of[std::size_t(j * k + i)] = next_++;
        }
    }
    // 3. the matrix
    return place(of, k, k);
}

Tensor SemidefVariables::matrix(int64_t r, int64_t s) {
    // 1. one variable per entry
    std::vector<int64_t> of(std::size_t(r * s));
    std::iota(of.begin(), of.end(), next_);
    next_ += r * s;
    // 2. the matrix
    return place(of, r, s);
}

Tensor SemidefVariables::scalar() { return matrix(1, 1); }

Tensor SemidefVariables::constant(const Tensor &M) const {
    // 1. M, and a zero matrix per variable
    const Shape one{1, M.shape()[0], M.shape()[1]}, others{n_, M.shape()[0], M.shape()[1]};
    return Tensor::concat({M.reshape(one), M.zeros_like(others)}, 0);
}

SemidefProg SemidefVariables::minimize(const Tensor &e, std::vector<SemidefBlock> blocks) const {
    // 1. the constraints
    SemidefProg p;
    p.n = n_;
    p.blocks = std::move(blocks);
    // 2. the cost, without its constant
    if (e.defined()) {
        p.c = e.slice(0, 1, n_ + 1).reshape({n_});
    }
    // 3. the program
    return p;
}

Tensor SemidefVariables::value(const Tensor &e, const SemidefProgResult &r) {
    // 1. the weights (1, x) of the matrices
    std::vector<double> weights = {1.0};
    weights.insert(weights.end(), r.x.begin(), r.x.end());
    // 2. their combination
    const int64_t count = e.shape()[0], size = e.shape()[1] * e.shape()[2];
    const Tensor flat = Tensor::like(e, weights, {1, count}).matmul(e.reshape({count, size}));
    // 3. as a matrix
    return flat.reshape({e.shape()[1], e.shape()[2]});
}

Tensor block_matrix(const std::vector<std::vector<Tensor>> &rows) {
    // 1. one matrix per row
    std::vector<Tensor> joined;
    joined.reserve(rows.size());
    // 2. the entries of a row next to each other
    for (const std::vector<Tensor> &row : rows) {
        joined.push_back(Tensor::concat(row, -1));
    }
    // 3. the rows below each other
    return Tensor::concat(joined, -2);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
