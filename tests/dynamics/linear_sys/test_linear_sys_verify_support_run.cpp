// test_linear_sys_verify_support_run - what the run of reachavoid:supportFunc decides by
//
// The growth bound of the record against the matrix exponential: over the steps, the scaled norm of
// e^{At} stays below Y f^k, with f the closed form of the bound that was taken (the balanced log
// norm, or the rate 1 / T of the energy weight). Which passes a run takes with that bound and with
// the Lyapunov weight: a weight only where an error of rounding hides an open distance and mu T is
// above 1. States that no halfspace sees change no value of any pass, and are in the initial state
// of a falsification. Halfspaces that see no state at all. The banded propagation of 128 states
// against the dense one and against the exact peak.

// Authors:       Claude Sonnet 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has no rounding errors, growth bound or record of its passes

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/threads.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "spec_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::specification::Specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;

/// A verification and the record of its passes.
struct Run {
    VerifyResult res;
    std::vector<VerifySupportPassRecord> passes;
    int warnings = 0;
};

/// verify of x' = A x against the safe halfspaces rows[i] y <= d[i], with the warnings counted.
Run aux_run(const LinearSys &sys, const Zonotope &R0, double t_final, const std::vector<Vec> &rows,
            const Vec &d, const alg::ReachAvoidSupportFunction &options = {},
            const std::vector<std::optional<cora::specification::TimeSpan>> &windows = {}) {
    std::vector<Specification> specs;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto H = test::halfspace(test::column(rows[i]), d[i]);
        specs.push_back(Specification::safe_set(H));
        if (i < windows.size() && windows[i]) {
            specs.back() = specs.back().with_time(windows[i]->first, windows[i]->second);
        }
    }
    // without inputs
    const int64_t m = sys.B() ? sys.B()->shape()[1] : 1;
    const Zonotope U(Tensor::zeros({m}), Tensor::zeros({0, m}));
    Run out;
    const WarningHandler before = set_warning_handler([&](const Message &) { ++out.warnings; });
    priv_trace_verify_support(&out.passes);
    out.res = sys.verify({R0, U, t_final}, specs, options);
    priv_trace_verify_support(nullptr);
    set_warning_handler(before);
    return out;
}

LinearSys aux_system(const Vec &A, std::size_t n, const std::optional<Tensor> &C = std::nullopt) {
    const auto k = static_cast<int64_t>(n);
    return LinearSys(Tensor::from_data(A, {k, k}), Tensor::zeros({k, 1}), C);
}

/// A box of radius r about c.
Zonotope aux_box(const Vec &c, double r) {
    const auto n = static_cast<int64_t>(c.size());
    return Zonotope(Tensor::from_data(c, {n}), Tensor::eye(n) * r);
}


/// Two records within the rounding of their sums.
bool aux_close(const Vec &a, const Vec &b, std::size_t every) {
    if (a.size() * every != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t q = 0; q < every; ++q) {
            if (!(std::abs(a[i] - b[i * every + q]) <= 1e-9 * (1.0 + std::abs(a[i])))) {
                return false;
            }
        }
    }
    return true;
}


// The growth bound --------------------------------------------------------------------------------

/// The largest row sum of |S^-1 e^{At} S| for the scales s of A.
double aux_scaled_norm(const Vec &A, std::size_t n, double t) {
    const Vec s = priv_verify_balance_scales(A, static_cast<int64_t>(n));
    const auto k = static_cast<int64_t>(n);
    const Vec E = (Tensor::from_data(A, {k, k}) * t).expm().data();
    double norm = 0;
    for (std::size_t i = 0; i < n; ++i) {
        double row = 0;
        for (std::size_t j = 0; j < n; ++j) {
            row += std::abs(E[i * n + j]) * s[j] / s[i];
        }
        norm = std::max(norm, row);
    }
    return norm;
}

/// The balanced log norm: the largest a_ii + sum_{j != i} |a_ij| s_j / s_i.
double aux_log_norm(const Vec &A, std::size_t n) {
    const Vec s = priv_verify_balance_scales(A, static_cast<int64_t>(n));
    double mu = -1e300;
    for (std::size_t i = 0; i < n; ++i) {
        double row = A[i * n + i];
        for (std::size_t j = 0; j < n; ++j) {
            row += j == i ? 0.0 : std::abs(A[i * n + j]) * s[j] / s[i];
        }
        mu = std::max(mu, row);
    }
    return mu;
}

/// Every pass of the run keeps ||S^-1 e^{A k dt} S|| <= Y f^k; unweighted, f is e^{rate dt}.
void aux_growth(const std::string &name, const Vec &A, std::size_t n, double t_final,
                std::optional<double> rate) {
    const Zonotope R0 = aux_box(Vec(n, 1.0), 0.01);
    const Run run = aux_run(aux_system(A, n), R0, t_final, {Vec(n, 1.0)}, {1e12});
    check(run.res.verified && !run.passes.empty(), name + ": verified");
    for (const VerifySupportPassRecord &p : run.passes) {
        if (!p.ran) {
            continue;
        }
        check(p.Y >= 1 && p.f >= 1, name + ": factors of at least 1");
        if (rate && !p.weighted) {
            const double f = *rate > 0 ? std::exp(*rate * p.time_step) : 1.0;
            check(std::abs(p.f - f) <= 1e-12 * f, name + ": the rate of the bound");
        }
        // the bound over some multiples of the step
        for (int k = 1; k <= p.steps; k += 1 + p.steps / 16) {
            const double norm = aux_scaled_norm(A, n, k * p.time_step);
            check(norm <= p.Y * std::pow(p.f, k) * (1 + 1e-9),
                  name + ": the norm at step " + std::to_string(k));
        }
    }
}

void growth_bounds() {
    for (const auto &[name, A, T] :
         {std::tuple{"decay", Vec{-1, 0.5, 0.25, -2}, 3.0},
          std::tuple{"mild growth", Vec{0.1, 0.05, 0.02, 0.1}, 2.0},
          std::tuple{"shear", Vec{-1, 8, 0, -1}, 2.0}, std::tuple{"turn", Vec{0, 1, -1, 0}, 1.0},
          std::tuple{"growing", Vec{2, 1, 0, -1}, 1.5}}) {
        // no energy form here: the balanced log norm
        aux_growth(name, A, 2, T, std::max(0.0, aux_log_norm(A, 2)));
    }
    // x'' = -K x - x' of two masses: no log norm bounds it, its energy weight does at rate 1 / T
    const Vec beam{0, 0, 1, 0, 0, 0, 0, 1, -200, 100, -2, 1, 100, -200, 1, -2};
    for (const double T : {0.5, 2.0}) {
        aux_growth("masses T " + std::to_string(T), beam, 4, T, 1.0 / T);
    }
}


// Which bound a pass takes ------------------------------------------------------------------------

/// The shear x' = [[-1, 8], [0, -1]] x from (1, 1): x_1(t) = (1 + 8 t) e^{-t}, largest
/// 8 e^{-7/8} at t = 7/8. Its log norm is 7, so the errors grow like e^{7 t} while x decays.
Run aux_shear(double t_final, const Vec &row, double d, double shrink = 0.25) {
    alg::ReachAvoidSupportFunction options;
    options.shrink = shrink;
    const Zonotope R0(Tensor({1.0, 1.0}), Tensor::zeros({0, 2}));
    return aux_run(aux_system({-1, 8, 0, -1}, 2), R0, t_final, {row}, {d}, options);
}

/// The kinds of passes of a run in order, and its end.
std::string aux_shape(const Run &run) {
    std::string out;
    bool weighted = false;
    for (std::size_t i = 0; i < run.passes.size(); ++i) {
        if (i == 0 || run.passes[i].weighted != weighted) {
            weighted = run.passes[i].weighted;
            out += weighted ? "weighted, " : "plain, ";
        }
    }
    return out +
           (run.res.verified        ? "verified"
            : run.res.falsification ? "falsified"
                                    : "open") +
           ", warnings " + std::to_string(run.warnings);
}

void which_bound() {
    const double peak = 8 * std::exp(-7.0 / 8.0);
    const auto is = [](const Run &run, const std::string &want, const std::string &name) {
        check(aux_shape(run) == want, name + ": " + aux_shape(run));
    };
    // mu T = 7: above 1, so the weight is asked only where an error hides an open distance
    is(aux_shear(1.0, {1, 0}, 1.05 * peak), "plain, verified, warnings 0", "short, held");
    is(aux_shear(1.0, {1, 0}, 0.95 * peak), "plain, falsified, warnings 0", "short, violated");
    // T = 20: the upper distance at late times is below its error
    is(aux_shear(20.0, {1, 0}, 1.05 * peak), "plain, weighted, verified, warnings 0", "long, held");
    // x_1 >= 1e-6 is violated near t = 20 alone, where the lower distance is below its error
    is(aux_shear(20.0, {-1, 0}, -1e-6), "plain, weighted, falsified, warnings 0",
       "long, violated late");
    // T = 1 / 8, mu T below 1: never the weight
    is(aux_shear(0.125, {1, 0}, 2.0), "plain, verified, warnings 0", "mu T below 1");
    // open by the curvature alone, clear of the errors: smaller steps are the way, not the weight
    alg::ReachAvoidSupportFunction coarse;
    coarse.steps = 4;
    coarse.shrink = 1e-12;
    const Zonotope R0(Tensor({0.6, 0.8}), Tensor::zeros({0, 2}));
    is(aux_run(aux_system({0, 1, -1, 0}, 2), R0, 3.0, {{1, 0}}, {1.001}, coarse),
       "plain, open, warnings 0", "open but not hidden");
}


// States that no halfspace sees -------------------------------------------------------------------

/// Whether two records hold the same numbers.
bool aux_same(const VerifySupportPassRecord &a, const VerifySupportPassRecord &b) {
    return a.time_step == b.time_step && a.steps == b.steps && a.weighted == b.weighted &&
           a.outcome == b.outcome && a.rows == b.rows && a.r_d == b.r_d && a.Y == b.Y &&
           a.f == b.f && a.beta_f == b.beta_f && a.beta_w == b.beta_w && a.beta_g == b.beta_g &&
           a.beta_u == b.beta_u && a.E == b.E && a.up == b.up && a.curv == b.curv &&
           a.input_g == b.input_g && a.cw == b.cw && a.cwd == b.cwd && a.cov == b.cov &&
           a.cin == b.cin && a.low == b.low && a.flag == b.flag;
}

/// The states 1 and 3 of five, which read one another, against the system of these two; 0, 2 and 4
/// read them and are read by none. The two generators move state 0 by 7 and state 4 by 9 as much.
void unseen_states() {
    const Vec full{-9, 1, 0, 0,  0, 0,    -1, 0, 2, 0, 0,  0, 50,
                   1,  0, 0, -2, 0, -0.5, 0,  0, 3, 0, -1, 70};
    const Vec part{-1, 2, -2, -0.5};
    const Vec c{5, 1, 6, 0.5, 7};
    const Zonotope R0(Tensor::from_data(c, {5}),
                      Tensor({{7.0, 0.125, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.25, 9.0}}));
    const Zonotope R0_part(Tensor({1.0, 0.5}), Tensor({{0.125, 0.0}, {0.0, 0.25}}));
    for (const bool output : {false, true}) {
        const std::optional<Tensor> C =
            output ? std::optional<Tensor>(
                         Tensor({{0.0, 1.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 1.0, 0.0}}))
                   : std::nullopt;
        const LinearSys sys = aux_system(full, 5, C);
        const LinearSys sparse(SparseMatrix::from_dense(sys.A()), Tensor::zeros({5, 1}), C);
        // two rows over the outputs, or over the states
        const std::vector<Vec> rows = output ? std::vector<Vec>{{0, 1}, {-1, 0}}
                                             : std::vector<Vec>{{0, 0, 0, 1, 0}, {0, -1, 0, 0, 0}};
        for (const auto &[d0, d1] :
             {std::pair{3.0, 3.0}, std::pair{0.6, 3.0}, std::pair{3.0, 1.0}}) {
            const Run want =
                aux_run(aux_system(part, 2), R0_part, 2.0, {{0, 1}, {-1, 0}}, {d0, d1});
            for (const LinearSys *S : {&sys, &sparse}) {
                const Run got = aux_run(*S, R0, 2.0, rows, {d0, d1});
                const std::string at = std::string(output ? "outputs " : "states ") +
                                       std::to_string(d0) + " " + std::to_string(d1) +
                                       (S == &sparse ? " sparse" : "");
                // verdict, passes, steps and every value
                check(got.res.verified == want.res.verified &&
                          got.res.iterations == want.res.iterations &&
                          got.res.num_steps == want.res.num_steps &&
                          got.res.time_step == want.res.time_step &&
                          got.passes.size() == want.passes.size(),
                      at + ": the same run");
                for (std::size_t i = 0; i < got.passes.size() && i < want.passes.size(); ++i) {
                    check(aux_same(got.passes[i], want.passes[i]), at + ": the values of a pass");
                }
                check(got.res.falsification.has_value() == want.res.falsification.has_value(),
                      at + ": falsified or not");
                if (!got.res.falsification || !want.res.falsification) {
                    continue;
                }
                // the factors of the two generators, from the states that are seen
                const Vec x = got.res.falsification->x0.data();
                const Vec y = want.res.falsification->x0.data();
                const double s1 = (y[0] - 1.0) / 0.125, s2 = (y[1] - 0.5) / 0.25;
                check(got.res.falsification->time == want.res.falsification->time &&
                          x == Vec{5 + 7 * s1, y[0], 6, y[1], 7 + 9 * s2},
                      at + ": the initial state");
            }
        }
    }
}


// Halfspaces that see no state --------------------------------------------------------------------

/// y = 0 x: the distance of the row i is -d[i] for all times.
void nothing_seen() {
    const Tensor C({{0.0}});
    const LinearSys sys = aux_system({-1.0}, 1, C);
    const Zonotope R0(Tensor({1.0}), Tensor({{0.5}}));
    using Windows = std::vector<std::optional<cora::specification::TimeSpan>>;
    // verdict, whether a pass ran, warnings
    const auto shape = [&](const Vec &d, const Windows &windows) {
        const std::vector<Vec> rows(d.size(), Vec{1.0});
        const Run run = aux_run(sys, R0, 1.0, rows, d, {}, windows);
        return std::string(run.res.verified        ? "verified"
                           : run.res.falsification ? "falsified"
                                                   : "open") +
               (run.res.iterations == 0 ? ", no pass, " : ", passes, ") +
               std::to_string(run.warnings);
    };
    const cora::specification::TimeSpan later{0.25, 0.5};
    check(shape({0.0}, {}) == "open, no pass, 1", "on the boundary");
    check(shape({0.0, 1.0}, {}) == "open, no pass, 1", "on the boundary, then held");
    check(shape({1.0, 0.0}, {}) == "open, no pass, 1", "held, then on the boundary");
    check(shape({0.0}, {later}) == "open, no pass, 1", "on the boundary in a window");
    check(shape({0.0, -1.0}, {}) == "falsified, no pass, 0", "one violated");
    check(shape({-1.0, 0.0}, {}) == "falsified, no pass, 0", "violated first");
    check(shape({0.0, -1.0}, {std::nullopt, later}) == "falsified, passes, 0",
          "violated in a later window");
    check(shape({1.0}, {}) == "verified, passes, 0", "held");
}


// The banded propagation --------------------------------------------------------------------------

/// A chain x_i' = -x_i + a_i x_{i+1} of n states, each read by the row of ones: e^{A dt} is banded.
Vec aux_chain(std::size_t n) {
    Vec a(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        a[i * n + i] = -1.0;
        if (i + 1 < n) {
            // of both signs, so that the rows l_k have both
            a[i * n + i + 1] = (i % 4 == 1 ? -1.0 : 1.0) * (0.5 + 0.25 * double(i % 3));
        }
    }
    return a;
}

/// One row takes the band, the same row twice the dense products: the same run, and the verdicts
/// of the exact peak of 1' y.
void banded() {
    // the chain, its set and the exact peak
    const std::size_t n = 128;
    const Vec A = aux_chain(n), ones(n, 1.0);
    Vec c(n, 0.0), G(2 * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        c[i] = i % 16 == 15 ? 1.0 : 0.0;
        G[i] = 0.001;
        G[n + i] = i % 2 == 0 ? 0.002 : -0.002;
    }
    const Zonotope R0(Tensor::from_data(c, {int64_t(n)}), Tensor::from_data(G, {2, int64_t(n)}));
    const LinearSys sys = aux_system(A, n);
    double peak = -1e300;
    for (int k = 0; k <= 200; ++k) {
        const Vec E = (sys.A() * (2.0 * k / 200)).expm().data();
        double y = 0, g1 = 0, g2 = 0;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                y += E[i * n + j] * c[j];
                g1 += E[i * n + j] * G[j];
                g2 += E[i * n + j] * G[n + j];
            }
        }
        peak = std::max(peak, y + std::abs(g1) + std::abs(g2));
    }
    // above and below the peak, by both paths
    for (const double side : {1.01, 0.99}) {
        const std::string at = "banded " + std::to_string(side);
        const Run one = aux_run(sys, R0, 2.0, {ones}, {side * peak});
        const Run two = aux_run(sys, R0, 2.0, {ones, ones}, {side * peak, side * peak});
        check(side > 1 ? one.res.verified : one.res.falsification.has_value(),
              at + ": the verdict");
        check(one.res.verified == two.res.verified && one.res.iterations == two.res.iterations &&
                  one.res.num_steps == two.res.num_steps && one.passes.size() == two.passes.size(),
              at + ": the run of the dense products");
        for (std::size_t i = 0; i < one.passes.size() && i < two.passes.size(); ++i) {
            const VerifySupportPassRecord &a = one.passes[i], &b = two.passes[i];
            check(aux_close(a.up, b.up, 2) && aux_close(a.low, b.low, 2) &&
                      aux_close(a.curv, b.curv, 2) && aux_close(a.E, b.E, 2),
                  at + ": its distances");
        }
    }
}

/// The threads share the columns of a banded product: 1024 states on 4 and 7 threads give the run
/// of one, its values within the rounding of the dense products that follow.
void banded_threads() {
    const std::size_t n = 1024;
    const Zonotope R0 = aux_box(Vec(n, 1.0), 0.01);
    const LinearSys sys = aux_system(aux_chain(n), n);
    alg::ReachAvoidSupportFunction options;
    options.steps = 8;
    std::vector<Run> runs;
    const int before = max_threads();
    for (const int threads : {1, 4, 7}) {
        set_num_threads(threads);
        runs.push_back(aux_run(sys, R0, 0.5, {Vec(n, 1.0)}, {2000.0}, options));
    }
    set_num_threads(before);
    // every run against the one of a single thread
    for (const Run &run : runs) {
        check(run.res.verified && run.passes.size() == runs[0].passes.size(), "threads: verified");
        for (std::size_t i = 0; i < run.passes.size() && i < runs[0].passes.size(); ++i) {
            const VerifySupportPassRecord &a = runs[0].passes[i], &b = run.passes[i];
            check(a.flag == b.flag && aux_close(a.up, b.up, 1) && aux_close(a.low, b.low, 1) &&
                      aux_close(a.curv, b.curv, 1),
                  "threads: the same values");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. the bound of the growth and the passes that take it
    growth_bounds();
    which_bound();
    // 2. the states seen
    unseen_states();
    nothing_seen();
    // 3. the banded propagation
    banded();
    banded_threads();
    return test::finish("linearSys verify support run");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
