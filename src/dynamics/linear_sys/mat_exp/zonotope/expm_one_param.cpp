// expm_one_param - the Taylor series of the exponential of a matrix zonotope with one generator
//
//           K = sum_{k=0}^{max_order} r^k M(b)^k / k!,   M(b) = C + b G,   |b| <= 1
//
// The set K is a matrix zonotope in b: its l-th generator is sum_{k >= l} r^k / k! times the
// coefficient of b^l in M(b)^k, halved for even l, which moves the other half to the center (b^l
// lies in [0, 1] there). The remainder box is that of r times the interval matrix around A. The
// enclosure and the remainder are CORALean's MatExp.expmOneParam, operation by operation (theorem
// MatExp.exp_mem_expmOneParam); the powers and the input terms are computed apart
// (priv_expm_one_param_terms). With an input u(b) = c + b g in the same b, constant_input is the
// zonotope of sum_{k=1}^{max_order} r^k M(b)^(k-1) u(b) / k! in the same form. The start of the sum
// of a generator differs from MATLAB CORA (docs/cora-differences.md). Raises
// Error::dimension_mismatch if A is not square, or the input is not of dimension n;
// Error::wrong_value if A has not exactly one generator, max_order < 1, or the input has more than
// one generator.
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
//             one generator; optional, default: none
//
// Outputs:
//           R.enclosure - the matrix zonotope K
//           R.remainder - the remainder box of the interval matrix around A r
//           R.powers - the powers (r M)^k as matrix zonotopes, a generator per power of b
//           R.constant_input - with u_trans, the zonotope of the input terms, else none
//
// See also: expm_independent, mat_exp::exponential_remainder

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@matZonotope/expmOneParam.m
// CORALean: ContDynamics/LinearSys/MatExp/Operations/ExpmOneParamFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/mat_exp/private/priv_expm_one_param_terms.h"
#include "dynamics/linear_sys/private/priv_float_scalars.h"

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


// The series of the theorem ----------------------------------------------------------------------

/// The sum over k = l to N of r^k / k! times the coefficient of b^l in M(b)^k, from 0 upwards.
Tensor aux_coefficient(const std::vector<std::vector<Tensor>> &T, double r, int64_t l) {
    Tensor sum = T[0][0].zeros_like();
    for (int64_t k = l; k < static_cast<int64_t>(T.size()); ++k) {
        sum = sum + T[k][l] * priv_float_taylor_coeff(r, static_cast<int>(k)).second;
    }
    return sum;
}

/// The center v_0 plus the halves of the even coefficients, and the generators v_l (l odd) and
/// v_l / 2 (l even), in the order of the theorem.
std::pair<Tensor, Tensor> aux_enclosure(const std::vector<std::vector<Tensor>> &T, double r,
                                        int64_t N) {
    Tensor halves = T[0][0].zeros_like();
    std::vector<Tensor> generators;
    for (int64_t l = 1; l <= N; ++l) {
        Tensor v = aux_coefficient(T, r, l);
        if (l % 2 == 0) {
            v = v * 0.5;
            halves = halves + v;
        }
        generators.push_back(std::move(v));
    }
    return {aux_coefficient(T, r, 0) + halves, Tensor::stack(generators, -3)};
}

/// The result for the set (C, G) and the input u, if there is one.
mat_exp::ExpmOneParamResult aux_expm(const Zonotope &A, double r, int64_t N, const Zonotope *u) {
    const Tensor &C = A.center();
    const Tensor G = A.generators().slice(-3, 0, 1).squeeze(-3);
    const auto T = aux_coefficients(C, G, N);
    const auto [center, generators] = aux_enclosure(T, r, N);
    // the remainder of the interval matrix r [C - |G|, C + |G|]
    const Tensor radius = G.abs();
    const Interval box = priv_float_smul(Interval::matrix(C - radius, C + radius), r, r);
    return {Zonotope::matrix(center, generators), mat_exp::exponential_remainder(box, N),
            priv_expm_one_param_powers(A, T, r), priv_expm_one_param_input(T, r, u)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of expm_one_param are wrong.
void aux_check_inputs(const Zonotope &A, int64_t max_order,
                      const std::optional<Zonotope> &u_trans) {
    // a square set with one generator, an order, and an input that fits
    if (!(A.center().size(-2) == A.center().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch, "the matrix zonotope must be square, got " +
                                                 std::to_string(A.center().size(-2)) + " x " +
                                                 std::to_string(A.center().size(-1)));
    }
    if (!(A.nr_generators() == 1)) {
        CORA_FAIL(Error::wrong_value, "the matrix zonotope needs exactly one generator, got " +
                                          std::to_string(A.nr_generators()));
    }
    if (!(max_order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the order must be at least 1, got " + std::to_string(max_order));
    }
    // an input of the dimension of the matrices, with at most one generator
    if (!(!u_trans || u_trans->dim() == A.center().size(-2))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the input needs " + std::to_string(A.center().size(-2)) + " dimensions, got " +
                      std::to_string(u_trans->dim()));
    }
    if (!(!u_trans || u_trans->nr_generators() <= 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("an input with more than one generator is not "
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
