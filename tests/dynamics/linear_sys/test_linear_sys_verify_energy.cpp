// test_linear_sys_verify_energy - the energy weight of a second-order system and its growth bound
//
// A beam of masses on springs, A = [[0, I, 0], [-K, -C, F], [0, 0, 0]]: no logarithmic norm bounds
// its growth, but the energy does not grow. The weight P of priv_verify_energy_weight must have the
// form blockdiag(sym(DK), D, beta I) (positive on the diagonal of the velocities), the factor of
// priv_verify_energy_growth must be at least 1 (e^{0 A} = I), and a matrix off the form has no
// weight. The values against CORALean's float definitions are checked in the oracle test
// test_lean_linear_sys_verify_support.

// Authors:       Claude Opus 5.5
// Written:       19-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: no CORA counterpart.
// CORA.cpp: coracpp/linearSys/verify_energy

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "dynamics/linear_sys/private/priv_verify_energy.h"
#include "dynamics/linear_sys/private/priv_verify_exp_ball.h"
#include "spec_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A beam of h masses m on springs k (fixed ends), damping alpha + beta K, and z inputs pushing the
/// last mass: [[0, I, 0], [-K, -C, F], [0, 0, 0]] with K = M^-1 K_s, row-major (2h + z, 2h + z).
std::vector<double> aux_beam(int64_t h, double k, const std::vector<double> &m, double alpha,
                             double beta, int64_t z) {
    const int64_t n = 2 * h + z;
    std::vector<double> a(std::size_t(n) * n, 0.0);
    auto at = [&](int64_t i, int64_t j) -> double & { return a[std::size_t(i * n + j)]; };
    for (int64_t i = 0; i < h; ++i) {
        at(i, h + i) = 1.0;
        const double mi = m[std::size_t(i) % m.size()];
        for (int64_t j = std::max<int64_t>(0, i - 1); j <= std::min(h - 1, i + 1); ++j) {
            const double kij = (i == j ? 2.0 * k : -k) / mi;
            at(h + i, j) = -kij;
            at(h + i, h + j) = -(i == j ? alpha + beta * kij : beta * kij);
        }
    }
    for (int64_t q = 0; q < z; ++q) {
        at(2 * h - 1 - q, 2 * h + q) = 1.0 / double(q + 1);
    }
    return a;
}

/// The weight and the factor of a beam at t_final: the weight has h positions and a positive
/// diagonal, the factor is at least 1.
void aux_beam_check(const std::string &name, int64_t h, double k, double alpha, double beta,
                    int64_t z, double t_final) {
    const int64_t n = 2 * h + z;
    const std::vector<double> a = aux_beam(h, k, {1.0, 2.0, 1.0, 3.0}, alpha, beta, z);
    const double r = 1.0 / t_final;
    const std::optional<EnergyWeight> w = priv_verify_energy_weight(a, n, r);
    check(w.has_value(), name + ": a weight");
    if (!w) {
        return;
    }
    check(w->h == h, name + ": the positions");
    check(w->P.size() == std::size_t(n), name + ": a row per state");
    bool positive = true;
    for (int64_t i = 0; i < n; ++i) {
        for (const auto &[j, v] : w->P[std::size_t(i)]) {
            if (i == j && !(v > 0)) {
                positive = false;
            }
        }
    }
    check(positive, name + ": a positive diagonal");
    const std::optional<double> kappa =
        priv_verify_energy_growth(a, priv_verify_balance_scales(a, n), n, r);
    check(kappa.has_value() && *kappa >= 1.0 && std::isfinite(*kappa), name + ": a factor >= 1");
}

/// A finite A whose square overflows: the zeros of the next product are 0 * Inf, NaN. The
/// corrections F and G are refused, the radius of e^{A dt} bounds nothing, and verify proves
/// nothing.
void overflow_refuses() {
    const std::vector<double> a{0, 1e200, 0, 0, 0, 1e200, 0, 0, 0};
    const std::vector<double> ones(3, 1.0);
    VerifyPowers P(a, 3);
    check(std::isinf(P.power(2)[2]) && std::isnan(P.power(3)[0]), "overflow: 0 * Inf is NaN");
    // with the zero terms skipped the sum of F stopped, with the bound -Inf
    const std::vector<double> small{0, 1e160, 0, 0, 0, 1e160, 0, 0, 0};
    VerifyPowers Ps(small, 3);
    const std::vector<double> ss = priv_verify_balance_scales(small, 3);
    check(!priv_verify_correction_state(Ps, ss, 1e-161).has_value(), "overflow: no F");
    check(!priv_verify_correction_input(Ps, ss, 1e-161).has_value(), "overflow: no G");
    // an infinite entry: the first power is I A
    VerifyPowers Q({0, INFINITY, 0, 0}, 2);
    check(std::isnan(Q.power(1)[3]), "infinite entry: the first power has 0 * Inf");
    // e^{A dt} with a small balanced norm and an entry that overflows: no finite radius
    const Tensor A = Tensor::from_data(a, {3, 3});
    const std::vector<double> scales{std::ldexp(1.0, 700), 1.0, std::ldexp(1.0, -700)};
    const std::optional<VerifyExpBall> ball = priv_verify_exp_ball(A, scales, 1.0);
    check(ball && !std::isfinite(ball->D.data()[2]), "overflow: an entry of e^{A dt}");
    check(ball && std::isnan(ball->r), "overflow: the radius bounds nothing");
    // a NaN in any row counts in the norms
    const std::vector<double> nan_last{1, 0, 0, NAN};
    check(std::isnan(priv_verify_scaled_norm_up(nan_last, ones, 2)), "the norm keeps a NaN");
    check(std::isnan(priv_verify_log_norm_up(nan_last, ones, 2)), "the log norm keeps a NaN");
    // the whole zonotope algorithm: x_1 leaves the safe set, and it must not be verified
    const sets::Zonotope R0(Tensor::from_data({0, 0, 1}, {3}), A.zeros_like({0, 3}));
    const sets::Zonotope none(A.zeros_like({1}), A.zeros_like({0, 1}));
    const VerifyResult r = LinearSys(A, A.zeros_like({3, 1}))
                               .verify({R0, none, 1.0},
                                       {specification::Specification::safe_set(
                                           test::halfspace(test::column({1, 0, 0}), 1.0))},
                                       alg::ReachAvoidZonotope{});
    check(!r.verified, "overflow: not verified");
}

/// The solution of a constant input when an order of its series overflows: its zero terms count
/// (0 * Inf is NaN), so the series does not stop there and there is no solution, for the center u0
/// as for the columns of M. A finite order gives one.
void overflow_has_no_input_solution() {
    const std::vector<double> zero(3, 0.0), second{0, 1, 0};
    for (const double large : {1e200, 1.0}) {
        // A^2 / 2 has the entry large^2 / 2, on a column where the input is 0
        const std::vector<double> a{0, large, 0, 0, 0, large, 0, 0, 0};
        // scales with a small norm, so that the remainder does not refuse the large entries
        const int e = large == 1.0 ? 0 : 700;
        const std::vector<double> scales{std::ldexp(1.0, e), 1.0, std::ldexp(1.0, -e)};
        for (const bool center : {true, false}) {
            VerifyPowers P(a, 3);
            const std::optional<VerifyInputSolution> b = priv_verify_input_solution(
                P, scales, 1.0, center ? second : zero, center ? zero : second, 1);
            const std::string name = center ? "the center: " : "the generator: ";
            check(b.has_value() == (large == 1.0), name + "a solution of finite orders only");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    aux_beam_check("beam 3", 3, 100.0, 0.1, 0.01, 1, 1.0);
    aux_beam_check("beam 4 no input", 4, 50.0, 0.05, 0.02, 0, 2.0);
    aux_beam_check("beam 2 two inputs", 2, 1e4, 1.0, 1e-3, 2, 0.01);

    // undamped: no decay, but the weight still bounds the growth over one time unit
    const std::vector<double> undamped = aux_beam(3, 10.0, {1.0, 2.0, 1.0, 3.0}, 0.0, 0.0, 1);
    const std::optional<double> factor =
        priv_verify_energy_growth(undamped, priv_verify_balance_scales(undamped, 7), 7, 1.0);
    check(factor.has_value() && *factor >= 1.0, "undamped: a factor >= 1");

    // one ulp off the form: no weight; a heat chain has no positions
    std::vector<double> off = aux_beam(3, 100.0, {1.0, 2.0, 1.0, 3.0}, 0.1, 0.01, 1);
    off[3] = std::nextafter(1.0, 2.0);
    check(!priv_verify_energy_weight(off, 7, 1.0).has_value(), "one ulp off: no weight");
    const std::vector<double> chain{-1, 1, 0, 1, -2, 1, 0, 1, -1};
    check(!priv_verify_energy_weight(chain, 3, 1.0).has_value(), "heat: no weight");
    overflow_refuses();
    overflow_has_no_input_solution();
    return test::finish("linear_sys verify energy");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
