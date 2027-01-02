// cubic_map - an enclosure of a cubic map of zonotopes
//
// The map is z_i = sum_k x_k (x' T[i][k] x). The generators of the result are the monomials
// beta_k beta_j beta_c of the generator factors, which a zonotope frees to [-1, 1]:
// (N + 1)(N + 2)(N + 3) / 6 - 1 of them for N generators.
//
// Syntax:
//           Zres = Z.cubic_map(T);
//           Zres = Z.cubic_map(T, ind);
//           Zres = Z.cubic_map(Z2, Z3, T, ind);
//
// Inputs:
//           Z - a zonotope of dimension n
//           T - the cubic map: T[i][k] is an (n, n) matrix, a list of lists
//           ind - for each output i the k that enter it; optional, default: all columns of T
//           Z2 - the zonotope of the second factor, of dimension n
//           Z3 - the zonotope of the third factor, of dimension n
//
// Outputs:
//           Zres - a zonotope with one dimension per row of T that contains the image
//
// Guarantee: outer
//
// See also: linear_map, plus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/cubMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Shapes and indices ------------------------------------------------------------------------------

/// The shape of the batch of `like` followed by `tail`.
Shape aux_shape(const Tensor &like, std::initializer_list<int64_t> tail) {
    Shape shape;
    for (int64_t i = 0; i + 2 < like.ndim(); ++i) {
        shape.push_back(like.shape()[i]);
    }
    for (const int64_t size : tail) {
        shape.push_back(size);
    }
    return shape;
}

/// [c G]: the center as the first column, then the generators as columns.
Tensor aux_full(const Zonotope &Z) {
    return Tensor::concat({Z.center().expand_dims(-2), Z.generators()}, -2).matrix_transpose();
}

/// The columns of T that enter output i: ind[i], or all of them.
std::vector<std::vector<int64_t>> aux_indices(const std::vector<std::vector<Tensor>> &T,
                                              const std::vector<std::vector<int64_t>> &ind) {
    if (!ind.empty()) {
        return ind;
    }
    std::vector<int64_t> all(T.front().size());
    for (std::size_t k = 0; k < all.size(); ++k) {
        all[k] = int64_t(k);
    }
    return std::vector<std::vector<int64_t>>(T.size(), all);
}

/// The monomials (k, j, h) of z_k z_j z_h with k <= j <= h, in lexicographic order.
std::vector<int64_t> aux_ordered_triples(int64_t N) {
    std::vector<int64_t> flat;
    for (int64_t k = 0; k < N; ++k) {
        for (int64_t j = k; j < N; ++j) {
            for (int64_t h = j; h < N; ++h) {
                flat.push_back((k * N + j) * N + h);
            }
        }
    }
    return flat;
}

/// A mask (N, N, N) of the entries (j, a, b) for which `holds(j, a, b)`, like `like`.
template <class F>
Tensor aux_mask(const Tensor &like, int64_t N, F holds) {
    std::vector<double> mask;
    for (int64_t j = 0; j < N; ++j) {
        for (int64_t a = 0; a < N; ++a) {
            for (int64_t b = 0; b < N; ++b) {
                mask.push_back(holds(j, a, b) ? 1.0 : 0.0);
            }
        }
    }
    return Tensor::like(like, mask, {N, N, N});
}

/// The axes of a tensor with `batch` leading axes that exchange its last three as `order` says.
std::vector<int> aux_axes(int64_t batch, std::array<int, 3> order) {
    std::vector<int> axes(batch + 3);
    for (int64_t i = 0; i < batch; ++i) {
        axes[i] = int(i);
    }
    for (int k = 0; k < 3; ++k) {
        axes[batch + k] = int(batch) + order[k];
    }
    return axes;
}


// The Two Maps -----------------------------------------------------------------------------------

/// Output i of the cubic map of one zonotope: the row of its center and generators.
Tensor aux_single_row(const Tensor &Zfull, const std::vector<Tensor> &Ti,
                      const std::vector<int64_t> &ind) {
    const int64_t N = Zfull.shape().back(), batch = Zfull.ndim() - 2;
    const Tensor Zt = Zfull.matrix_transpose();
    // W[j] is sum_k Zfull(ind_k, j) * (the upper triangle of Q_k + Q_k')
    Tensor W = Zfull.zeros_like(aux_shape(Zfull, {N, N, N}));
    for (const int64_t k : ind) {
        const Tensor Q = Zt.matmul(Ti[k]).matmul(Zfull);
        const Tensor folded = Q.triu() + Q.tril(-1).matrix_transpose();
        const Tensor factor = Zfull.slice(-2, k, k + 1).reshape(aux_shape(Zfull, {N, 1, 1}));
        W = W + folded.expand_dims(int(batch)).multiply(factor);
    }
    if (N == 1) {
        return W.reshape(aux_shape(Zfull, {1, 1})); // no generators: the center alone
    }

    // identical factors of different orders add: W[j,a,b] += W[a,j,b] (j<a<b), W[b,j,a] (j<=a<=b)
    const Tensor first =
        aux_mask(Zfull, N, [](int64_t j, int64_t a, int64_t b) { return j < a && a < b; });
    const Tensor second = aux_mask(
        Zfull, N, [](int64_t j, int64_t a, int64_t b) { return j <= a && a <= b && b > j; });
    W = Tensor::where(first, W + W.permute_dims(aux_axes(batch, {1, 0, 2})), W);
    W = Tensor::where(second, W + W.permute_dims(aux_axes(batch, {1, 2, 0})), W);

    // the pure squares: the center takes half of the other diagonal entries, those are halved
    const Tensor head = W.slice(-3, 0, 1);
    const Tensor diagonal = head.diagonal(), halved = diagonal * 0.5;
    const Tensor center_entry = diagonal.slice(-2, 0, 1) + halved.slice(-2, 1, N).sum(-2, true);
    const Tensor corrected = Tensor::concat({center_entry, halved.slice(-2, 1, N)}, -2);
    const Tensor fixed_head = Tensor::where(Zfull.eye_like(N), corrected.diag(), head);
    const Tensor all = Tensor::concat({fixed_head, W.slice(-3, 1, N)}, -3);

    // the entries k <= j <= h in a row
    return all.reshape(aux_shape(Zfull, {1, N * N * N})).take(aux_ordered_triples(N), -1);
}

/// Output i of the mixed cubic map (x1' T x2) x3: the row of center and generators.
Tensor aux_mixed_row(const std::array<Tensor, 3> &Zs, const std::vector<Tensor> &Ti,
                     const std::vector<int64_t> &ind) {
    const Tensor &Z1 = Zs[0], &Z2 = Zs[1], &Z3 = Zs[2];
    const int64_t N3 = Z3.shape().back(), Nq = Z1.shape().back() * Z2.shape().back();
    const Tensor Z1t = Z1.matrix_transpose();
    Tensor blocks = Z1.zeros_like(aux_shape(Z1, {N3, Nq}));
    for (const int64_t k : ind) {
        // the entries of the product matrix column by column, scaled by row k of the third
        const Tensor Q = Z1t.matmul(Ti[k]).matmul(Z2);
        const Tensor vec = Q.matrix_transpose().reshape(aux_shape(Q, {1, Nq}));
        const Tensor factor = Z3.slice(-2, k, k + 1).reshape(aux_shape(Z3, {N3, 1}));
        blocks = blocks + vec.multiply(factor);
    }
    return blocks.reshape(aux_shape(Z1, {1, N3 * Nq}));
}

/// The zonotope of the rows i = 0, 1, ... that `row(T[i], indices[i])` gives.
template <class F>
Zonotope aux_from_rows(const std::vector<std::vector<Tensor>> &T,
                       const std::vector<std::vector<int64_t>> &ind, F row) {
    const auto indices = aux_indices(T, ind);
    std::vector<Tensor> rows;
    rows.reserve(T.size());
    for (std::size_t i = 0; i < T.size(); ++i) {
        rows.push_back(row(T[i], indices[i]));
    }
    const Tensor all = Tensor::concat(rows, -2);
    // the output columns [c G] as a center and generator rows
    return {all.slice(-1, 0, 1).squeeze(-1),
            all.slice(-1, 1, all.shape().back()).matrix_transpose()};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::cubic_map are wrong.
void aux_check_inputs(const Zonotope &self, const std::vector<std::vector<Tensor>> &T,
                      const std::vector<std::vector<int64_t>> &ind) {
    const std::string problem = priv_cubic_map_problem(T, ind, self.dim());
    if (!(problem.empty())) {
        CORA_FAIL(Error::wrong_value, problem);
    }
}

/// Raises if the inputs of Zonotope::cubic_map are wrong.
void aux_check_inputs(const Zonotope &self, const std::vector<std::vector<Tensor>> &T,
                      const std::vector<std::vector<int64_t>> &ind, const Zonotope &Z2,
                      const Zonotope &Z3) {
    const std::string problem = priv_cubic_map_problem(T, ind, self.dim());
    if (!(problem.empty())) {
        CORA_FAIL(Error::wrong_value, problem);
    }
    if (!(Z2.dim() == self.dim() && Z3.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the zonotopes differ in dimension, " + std::to_string(self.dim()) + ", " +
                      std::to_string(Z2.dim()) + " and " + std::to_string(Z3.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::cubic_map(const std::vector<std::vector<Tensor>> &T,
                             const std::vector<std::vector<int64_t>> &ind) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, T, ind);
    }

    // 1. center and generators as one matrix
    const Tensor full = aux_full(*this);
    // 2. output i of the map for the matrices of row i
    return priv_untied(
        aux_from_rows(T, ind,
                      [&](const std::vector<Tensor> &Ti, const std::vector<int64_t> &k) {
                          return aux_single_row(full, Ti, k);
                      }),
        has_ids());
}

Zonotope Zonotope::cubic_map(const Zonotope &Z2, const Zonotope &Z3,
                             const std::vector<std::vector<Tensor>> &T,
                             const std::vector<std::vector<int64_t>> &ind) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, T, ind, Z2, Z3);
    }

    // 1. center and generators of each zonotope as one matrix
    const std::array<Tensor, 3> fulls{aux_full(*this), aux_full(Z2), aux_full(Z3)};
    // 2. output i of the map for the matrices of row i
    return priv_untied(
        aux_from_rows(T, ind,
                      [&](const std::vector<Tensor> &Ti, const std::vector<int64_t> &k) {
                          return aux_mixed_row(fulls, Ti, k);
                      }),
        has_ids() || Z2.has_ids() || Z3.has_ids());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
