// priv_expm_one_param_terms - the powers and the input terms of expm_one_param
//
// See also: priv_expm_one_param_terms.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/matZonotope/expm_one_param_terms

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/mat_exp/private/priv_expm_one_param_terms.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/mat_exp/private/priv_factorial.h"
#include "dynamics/linear_sys/private/priv_float_scalars.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The coefficients of b^i in M(b)^(k-1) u(b) for u(b) = c + b g, as aux_coefficients: [k][i].
std::vector<std::vector<Tensor>> aux_input_coefficients(const std::vector<std::vector<Tensor>> &T,
                                                        const Tensor &c, const Tensor &g) {
    std::vector<std::vector<Tensor>> U(T.size());
    for (std::size_t k = 1; k < T.size(); ++k) {
        for (std::size_t i = 0; i <= k; ++i) {
            Tensor term;
            if (i >= 1) {
                term = T[k - 1][i - 1].matmul(g);
            }
            if (i <= k - 1) {
                const Tensor with_center = T[k - 1][i].matmul(c);
                term = term.defined() ? term + with_center : with_center;
            }
            U[k].push_back(term);
        }
    }
    return U;
}

/// The sum of r^k / k! T[k] over the orders k = 1 to N with the leading term of each b^l: the
/// center with the halves of the even ones added,
/// and the generators for l = 1 to N.
std::pair<Tensor, Tensor> aux_taylor_terms(const std::vector<std::vector<Tensor>> &T, double r,
                                           int64_t N) {
    const auto factor = [&](int64_t k) { return std::pow(r, double(k)) / priv_factorial(k); };
    Tensor center = T[1][0] * r;
    for (int64_t k = 2; k <= N; ++k) {
        center = center + T[k][0] * factor(k);
    }
    std::vector<Tensor> generators;
    for (int64_t l = 1; l <= N; ++l) {
        Tensor sum = T[l][l] * factor(l);
        for (int64_t k = l + 1; k <= N; ++k) {
            sum = sum + T[k][l] * factor(k);
        }
        if (l % 2 == 0) {
            sum = sum * 0.5;
            center = center + sum;
        }
        generators.push_back(sum);
    }
    return {center, Tensor::stack(generators, -3)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

// NOLINT(length): the two nested loops of the recurrence
std::vector<std::vector<Tensor>> priv_expm_one_param_coefficients(const Tensor &C, const Tensor &G,
                                                                  int64_t N) {
    // 1. the power 0 is the identity
    std::vector<std::vector<Tensor>> T(N + 1);
    T[0] = {C.eye_like(C.size(-1)) + C.zeros_like()};
    // 2. each power from the one before: one more b by G, else C
    for (int64_t k = 1; k <= N; ++k) {
        for (int64_t i = 0; i <= k; ++i) {
            Tensor term;
            if (i >= 1) {
                term = T[k - 1][i - 1].matmul(G);
            }
            if (i <= k - 1) {
                const Tensor with_center = T[k - 1][i].matmul(C);
                term = term.defined() ? term + with_center : with_center;
            }
            T[k].push_back(term);
        }
    }
    // 3. the coefficients
    return T;
}

std::vector<Zonotope>
priv_expm_one_param_powers(const Zonotope &A, const std::vector<std::vector<Tensor>> &T, double r) {
    // 1. r M
    std::vector<Zonotope> powers{A * r};
    // 2. each higher power with a generator per power of b
    for (int64_t k = 2; k < static_cast<int64_t>(T.size()); ++k) {
        const std::vector<Tensor> terms(T[k].begin() + 1, T[k].end());
        powers.push_back(Zonotope::matrix(T[k][0], Tensor::stack(terms, -3)) *
                         priv_float_power(static_cast<int>(k), r));
    }
    // 3. the powers
    return powers;
}

std::optional<Zonotope> priv_expm_one_param_input(const std::vector<std::vector<Tensor>> &T,
                                                  double r, const Zonotope *u) {
    // 1. none without an input
    if (!u) {
        return std::nullopt;
    }
    // 2. u(b) = c + b g as columns
    const Tensor &c = u->center().expand_dims(-1);
    const Tensor g = u->nr_generators() == 0 ? c.zeros_like() : u->generators().matrix_transpose();
    // 3. the terms up to the order of T
    const auto N = static_cast<int64_t>(T.size()) - 1;
    const auto [center, generators] = aux_taylor_terms(aux_input_coefficients(T, c, g), r, N);
    // 4. the n x 1 matrices are the columns of the zonotope
    return Zonotope(center.squeeze(-1), generators.squeeze(-1));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
