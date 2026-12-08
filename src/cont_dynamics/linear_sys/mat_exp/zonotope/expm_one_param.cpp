// expm_one_param - the Taylor series of the exponential of a matrix zonotope with one generator
//
//           K = sum_{k=0}^{max_order} r^k M(b)^k / k!,   M(b) = C + b G,   |b| <= 1
//
// The set K is a matrix zonotope in b: its l-th generator is sum_{k >= l} r^k / k! times the
// coefficient of b^l in M(b)^k, halved for even l, which moves the other half to the center (b^l
// lies in [0, 1] there). With an input u(b) = c + b g in the same b, constant_input is the zonotope
// of sum_{k=1}^{max_order} r^k M(b)^(k-1) u(b) / k! in the same form. The remainder box is that of
// the interval matrix around A r. The start of the sum of a generator differs from MATLAB CORA
// (docs/cora-differences.md).
//
// Syntax:
//           auto R = mat_exp::expm_one_param(A, r, max_order);
//           auto R = mat_exp::expm_one_param(A, r, max_order, u_trans);
//
// Inputs:
//           A - a matrix zonotope with exactly one generator, center C (batch..., n, n) and
//             generator G
//           r - the step
//           max_order - the order of the series, at least 1
//           u_trans - the input zonotope u(b) = c + b g in the same b, of dimension n with at most
//             one generator; default: none
//
// Outputs:
//           R.enclosure - the matrix zonotope K
//           R.remainder - the remainder box of the interval matrix around A r
//           R.powers - the powers (r M)^k as matrix zonotopes, a generator per power of b
//           R.constant_input - with u_trans, the zonotope of the input terms, else none
//
// Errors:
//           Error::dimension_mismatch - A is not square, or the input is not of dimension n
//           Error::wrong_value - A has not exactly one generator, max_order < 1, or the input has
//             more than one generator
//
// See also: expm_independent, mat_exp::exponential_remainder

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@matZonotope/expmOneParam.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/mat_exp/private/priv_factorial.h"
#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The coefficients of the powers ------------------------------------------------------------------

/// T[k][i] for k = 0 to N and i = 0 to k: the coefficient of b^i in (C + b G)^k.
std::vector<std::vector<Tensor>> aux_coefficients(const Tensor &C, const Tensor &G, int64_t N) {
    std::vector<std::vector<Tensor>> T(N + 1);
    T[0] = {C.eye_like(C.size(-1)) + C.zeros_like()};
    for (int64_t k = 1; k <= N; ++k) {
        for (int64_t i = 0; i <= k; ++i) {
            // the power one lower, times G (one more b) or times C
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
    return T;
}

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


// The sums of the series --------------------------------------------------------------------------

/// The sum of r^k / k! T[k] over the orders k = 1 to N with the leading term of each b^l: the
/// center (plus `start`, the identity for the state) with the halves of the even ones added,
/// and the generators for l = 1 to N.
std::pair<Tensor, Tensor> aux_taylor_terms(const std::vector<std::vector<Tensor>> &T, double r,
                                           int64_t N, const Tensor &start) {
    const auto factor = [&](int64_t k) { return std::pow(r, double(k)) / priv_factorial(k); };
    Tensor center = T[1][0] * r;
    if (start.defined()) {
        center = start + center;
    }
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

/// The result for the set (C, G) and the input u, if there is one.
mat_exp::ExpmOneParamResult aux_expm(const Zonotope &A, double r, int64_t N, const Zonotope *u) {
    const Tensor &C = A.center();
    const Tensor G = A.generators().slice(-3, 0, 1).squeeze(-3);
    const auto T = aux_coefficients(C, G, N);
    const auto [center, generators] = aux_taylor_terms(T, r, N, C.eye_like(C.size(-1)));
    std::vector<Zonotope> powers{A * r};
    for (int64_t k = 2; k <= N; ++k) {
        const std::vector<Tensor> terms(T[k].begin() + 1, T[k].end());
        powers.push_back(Zonotope::matrix(T[k][0], Tensor::stack(terms, -3)) *
                         std::pow(r, double(k)));
    }
    std::optional<Zonotope> constant_input;
    if (u) {
        const Tensor &c = u->center().expand_dims(-1);
        const Tensor g =
            u->nr_generators() == 0 ? c.zeros_like() : u->generators().matrix_transpose();
        const auto [input_center, input_generators] =
            aux_taylor_terms(aux_input_coefficients(T, c, g), r, N, Tensor());
        // the n x 1 matrices of the input terms are the columns of the zonotope
        constant_input = Zonotope(input_center.squeeze(-1), input_generators.squeeze(-1));
    }
    return {Zonotope::matrix(center, generators),
            mat_exp::exponential_remainder((A * r).interval(), N), std::move(powers),
            std::move(constant_input)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of expm_one_param are wrong.
void aux_check_inputs(const Zonotope &A, int64_t max_order,
                      const std::optional<Zonotope> &u_trans) {
    // a square set with one generator, an order, and an input that fits
    if (!(A.center().size(-2) == A.center().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "expm_one_param: the matrix zonotope must be square, got " +
                      std::to_string(A.center().size(-2)) + " x " +
                      std::to_string(A.center().size(-1)));
    }
    if (!(A.nr_generators() == 1)) {
        CORA_FAIL(Error::wrong_value,
                  "expm_one_param: the matrix zonotope needs exactly one generator, got " +
                      std::to_string(A.nr_generators()));
    }
    if (!(max_order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "expm_one_param: the order must be at least 1, got " + std::to_string(max_order));
    }
    // an input of the dimension of the matrices, with at most one generator
    if (!(!u_trans || u_trans->dim() == A.center().size(-2))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "expm_one_param: the input needs " + std::to_string(A.center().size(-2)) +
                      " dimensions, got " + std::to_string(u_trans->dim()));
    }
    if (!(!u_trans || u_trans->nr_generators() <= 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("expm_one_param: an input with more than one generator is not "
                              "supported, as in CORA the set it gives is meant for one"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

mat_exp::ExpmOneParamResult mat_exp::expm_one_param(const Zonotope &A, double r, int64_t max_order,
                                                    const std::optional<Zonotope> &u_trans) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, max_order, u_trans);
    }

    // 1. without an input the series is the matrix exponential only
    return aux_expm(A, r, max_order, u_trans ? &*u_trans : nullptr);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
