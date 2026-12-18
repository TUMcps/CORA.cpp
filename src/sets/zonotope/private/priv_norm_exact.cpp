// priv_norm_exact - the point of a zonotope of largest Euclidean norm
//
// The maximum of ||c + G'u|| over u in [-1, 1]^m is reached at a vertex u in {-1, 1}^m; the 2^m
// sign vectors are visited in Gray code order (one sign changes per step, the point is updated by
// twice a generator) and the first one of largest norm is kept. More than 24 generators are
// refused: CORA solves a mixed-integer program (with MOSEK or YALMIP) and has no limit.
//
// Syntax:
//           Tensor x = priv_norm_exact(c, G);
//
// Inputs:
//           c - the center (n)
//           G - the generators, one per row (m, n)
//
// Outputs:
//           x - the point c + G'u of largest norm (n)
//
// See also: Zonotope::norm, Zonotope::norm_maximizer

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@zonotope/private/priv_norm_exact.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "sets/zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The squared norm of the vector.
double aux_square(const std::vector<double> &x) {
    double sum = 0.0;
    for (const double v : x) {
        sum += v * v;
    }
    return sum;
}

/// The signs u in {-1, 1}^m of the vertex c + G'u of largest norm, the vertices visited in Gray
/// code order: step s flips the sign of the lowest set bit of s, the first of the largest wins.
std::vector<double> aux_best_signs(const std::vector<double> &c, const std::vector<double> &G,
                                   int64_t m, int64_t n) {
    // 1. the vertex of all signs +1
    std::vector<double> x = c, sign(static_cast<std::size_t>(m), 1.0);
    for (int64_t j = 0; j < m; ++j) {
        for (int64_t k = 0; k < n; ++k) {
            x[std::size_t(k)] += G[std::size_t(j * n + k)];
        }
    }
    // 2. the others
    double best = aux_square(x);
    std::vector<double> best_sign = sign;
    for (uint64_t s = 1; s < (uint64_t(1) << m); ++s) {
        std::size_t j = 0;
        while (((s >> j) & 1) == 0) {
            ++j;
        }
        for (int64_t k = 0; k < n; ++k) {
            x[std::size_t(k)] -= 2.0 * sign[j] * G[j * std::size_t(n) + std::size_t(k)];
        }
        sign[j] = -sign[j];
        if (aux_square(x) > best) {
            best = aux_square(x);
            best_sign = sign;
        }
    }
    return best_sign;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if there are too many generators for the enumeration of the vertices.
void aux_check_inputs(int64_t m) {
    if (!(m <= 24)) {
        CORA_FAIL(Error::not_supported, "the exact norm visits all 2^m vertices, not " +
                                            std::to_string(m) + " generators (at most 24)");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_norm_exact(const Tensor &c, const Tensor &G) {
    // 1. only so many vertices are visited
    const int64_t m = G.shape()[0], n = G.shape()[1];
    aux_check_inputs(m);
    // 2. the signs of the vertex of largest norm
    const std::vector<double> sign = aux_best_signs(c.detach().data(), G.detach().data(), m, n);
    // 3. the point from the signs (with the gradients of c and G)
    return c + Tensor::like(G, sign, {1, m}).matmul(G).reshape({n});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
