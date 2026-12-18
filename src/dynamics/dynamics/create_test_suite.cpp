// create_test_suite - random test suites of a discrete-time system for conformance
//
// Each of the n_m test cases has a nominal input of n_k steps, one curve per input, and a nominal
// initial state; its n_s realizations start at the nominal state plus a point of R0 and add a
// point of U to the input of every step (extreme points, each with probability p_extr), and the
// system's outputs are recorded. A curve is zero but on a window of round(c * n_k) steps (at least
// 3) that starts at round(s * (n_k - window + 1)), and is clamped to [u_min, u_max]; its
// parameters (u_min, u_max, c, s, A1, A2) are a point of curve_set. On the window: "rand" draws
// uniformly in [u_min, u_max], "randn" A1 times a standard normal, "bezier" the cubic Bezier curve
// through (0, 0), (0.25, A1), (0.75, A2), (1, 0), "sigmoid" A1 / (1 + A2 / w exp(t_mid - t)) from
// 0, "sin_wave" A1 sin(2 pi A2 (t - 1) / w).
//
// Syntax:
//           Trajectory suite = create_test_suite(sys, problem, n_k, n_m, n_s, options, rng);
//           Trajectory suite = create_test_suite(sys, problem, n_k, n_m, n_s);
//
// Inputs:
//           sys - a discrete-time system (LinearSysDT, NonlinearSysDT, ...)
//           problem - initial_set R0 (required) and input_set U (optional)
//           n_k - the time points of a test case, at least 2
//           n_m - the test cases, at least 1
//           n_s - the realizations of a test case, at least 1
//           options - TestSuiteOptions; default: none of its fields
//           rng - the random generator; default: a fresh Rng(kSeed)
//
// Outputs:
//           suite - the nominal inputs u (n_m, n_k, m), the nominal initial states x
//             (n_m, 1, 1, n) and the outputs y (n_m, n_s, n_k, p), sampled at the system's step
//
// See also: test_suite.h, LinearSysDT::conform, LinearSysDT::isconform

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow, Zeqi Li
// CORA: contDynamics/@contDynamics/createTestSuite.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/test_suite.h"

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Refuses sizes below their least values, a problem without R0 and an unknown curve.
void aux_check(const ReachProblem<> &problem, int64_t n_k, int64_t n_m, int64_t n_s,
               const TestSuiteOptions &options) {
    if (!(n_k >= 2 && n_m >= 1 && n_s >= 1)) {
        CORA_FAIL(Error::wrong_value, "needs n_k >= 2, n_m >= 1 and n_s >= 1, got " +
                                          std::to_string(n_k) + ", " + std::to_string(n_m) + ", " +
                                          std::to_string(n_s));
    }
    if (!problem.initial_set) {
        CORA_FAIL(Error::wrong_value, std::string("the problem needs an initial_set"));
    }
    for (const std::string &c : options.input_curve) {
        if (c != "rand" && c != "randn" && c != "bezier" && c != "sigmoid" && c != "sin_wave") {
            CORA_FAIL(Error::wrong_value, "unknown input_curve '" + c +
                                              "'; use rand, randn, bezier, sigmoid or sin_wave");
        }
    }
    validate_options(options);
}


// The curves --------------------------------------------------------------------------------------

/// The cubic Bezier curve through (0, 0), (0.25 A1), (0.75, A2), (1, 0), sampled at 100 points and
/// interpolated linearly at the w points (t - 1) / (w - 1).
std::vector<double> aux_bezier(double A1, double A2, int64_t w) {
    const std::array<double, 4> px = {0, 0.25, 0.75, 1}, py = {0, A1, A2, 0};
    const std::array<double, 4> binom = {1, 3, 3, 1};
    std::vector<double> bx(100, 0.0), by(100, 0.0);
    for (std::size_t i = 0; i < 100; ++i) {
        const double x = double(i) / 99;
        for (std::size_t j = 0; j < 4; ++j) {
            const double b = binom[j] * std::pow(1 - x, double(3 - j)) * std::pow(x, double(j));
            bx[i] += b * px[j];
            by[i] += b * py[j];
        }
    }
    // linear interpolation at the points of the window
    std::vector<double> u(static_cast<std::size_t>(w));
    for (std::size_t t = 0; t < u.size(); ++t) {
        const double q = double(t) / double(w - 1);
        const auto hi = std::size_t(std::lower_bound(bx.begin(), bx.end(), q) - bx.begin());
        const std::size_t k = std::clamp<std::size_t>(hi, 1, 99);
        const double f = (q - bx[k - 1]) / (bx[k] - bx[k - 1]);
        u[t] = by[k - 1] + f * (by[k] - by[k - 1]);
    }
    return u;
}

/// The values of a curve on its window of w steps, from its parameters p.
std::vector<double> aux_window(const std::string &type, const std::vector<double> &p, int64_t w,
                               Rng &rng) {
    const double u_min = p[0], u_max = std::max(p[0] + 1e-3, p[1]), A1 = p[4], A2 = p[5];
    if (type == "bezier") {
        return aux_bezier(A1, A2, w);
    }
    std::vector<double> u(static_cast<std::size_t>(w));
    const double t_mid = std::round(double(w) / 2);
    const std::vector<double> z =
        type == "randn" ? rng.normal(u.size(), 1.0) : rng.uniform(u.size(), 0.0, 1.0);
    for (std::size_t i = 0; i < u.size(); ++i) {
        const double t = double(i + 1);
        u[i] = type == "rand"    ? u_min + (u_max - u_min) * z[i]
               : type == "randn" ? A1 * z[i]
               : type == "sigmoid"
                   ? A1 / (1 + A2 / double(w) * std::exp(-t + t_mid))
                   : A1 * std::sin(A2 * (2 * std::numbers::pi / double(w)) * (t - 1));
    }
    // the sigmoid starts at zero
    if (type == "sigmoid") {
        const double first = u[0];
        std::for_each(u.begin(), u.end(), [first](double &v) { v -= first; });
    }
    return u;
}

/// One curve of n_k steps: zero but on its window, clamped to [u_min, u_max].
std::vector<double> aux_curve(const std::string &type, const sets::Interval &box, int64_t n_k,
                              Rng &rng) {
    const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
    std::vector<double> p(6);
    for (std::size_t i = 0; i < 6; ++i) {
        p[i] = rng.uniform(lo[i], hi[i]);
    }
    // the window and its values
    const int64_t w =
        std::min<int64_t>(std::max<int64_t>(std::llround(p[2] * double(n_k)), 3), n_k);
    const int64_t start_max = n_k - w + 1;
    const int64_t start =
        std::min<int64_t>(std::max<int64_t>(std::llround(p[3] * double(start_max)), 1), start_max);
    const std::vector<double> values = aux_window(type, p, w, rng);
    std::vector<double> u(std::size_t(n_k), 0.0);
    std::copy(values.begin(), values.end(), u.begin() + (start - 1));
    // the clamp to [u_min, u_max]
    const double u_min = p[0], u_max = std::max(p[0] + 1e-3, p[1]);
    std::for_each(u.begin(), u.end(), [&](double &v) { v = std::clamp(v, u_min, u_max); });
    return u;
}

/// The nominal input (n_k, m) of a test case: one curve per input.
Tensor aux_nominal_input(int64_t m, int64_t n_k, const TestSuiteOptions &options,
                         const Tensor &like, Rng &rng) {
    const sets::Interval box = options.curve_set
                                   ? *options.curve_set
                                   : sets::Interval(Tensor::like(like, {-10, 1, 1, 0, 0, 0}, {6}),
                                                    Tensor::like(like, {-1, 10, 1, 0, 2, 2}, {6}));
    std::vector<double> u(std::size_t(n_k * m));
    for (int64_t i = 0; i < m; ++i) {
        const std::string &type =
            options
                .input_curve[std::min<std::size_t>(std::size_t(i), options.input_curve.size() - 1)];
        const std::vector<double> c = aux_curve(type, box, n_k, rng);
        for (int64_t k = 0; k < n_k; ++k) {
            u[std::size_t(k * m + i)] = c[std::size_t(k)];
        }
    }
    return Tensor::like(like, u, {n_k, m});
}


// The realizations --------------------------------------------------------------------------------

/// A point of S: extreme with probability p_extr.
Tensor aux_point(const sets::Zonotope &S, int64_t N, double p_extr, Rng &rng) {
    const bool extreme = rng.uniform(0.0, 1.0) < p_extr;
    return S.rand_point(N, extreme ? "extreme" : "standard", rng);
}

/// The outputs (n_s, n_k, p) of the n_s realizations of a test case.
Tensor aux_outputs(const DiscDynamics &sys, const ReachProblem<> &problem, const Tensor &x0,
                   const Tensor &u, int64_t n_s, double p_extr, Rng &rng) {
    const int64_t n_k = u.shape()[0], m = sys.input_dim();
    std::vector<Tensor> ys;
    for (int64_t s = 0; s < n_s; ++s) {
        // the start in x0 + R0 and the inputs in u + U
        SimulationProblem P{.initial_state = (x0 + aux_point(*problem.initial_set, 1, p_extr, rng)),
                            .t_final = double(n_k - 1) * sys.time_step(),
                            .with_output = true};
        if (m > 0) {
            const Tensor du = problem.input_set ? aux_point(*problem.input_set, n_k, p_extr, rng)
                                                : u.zeros_like();
            std::vector<Tensor> signal;
            signal.reserve(static_cast<std::size_t>(n_k));
            for (int64_t k = 0; k < n_k; ++k) {
                signal.push_back((u + du).slice(0, k, k + 1));
            }
            P.input_signal = signal;
        }
        const Tensor y = *sys.simulate(P).y();
        ys.push_back(y.reshape(Shape{n_k, y.shape().back()}));
    }
    return Tensor::stack(ys, 0);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory create_test_suite(const DiscDynamics &sys, const ReachProblem<> &problem, int64_t n_k,
                             int64_t n_m, int64_t n_s, const TestSuiteOptions &options, Rng &rng) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check(problem, n_k, n_m, n_s, options);
    }

    // 1. the shape of the data
    const Tensor &like = problem.initial_set->center();
    std::vector<Tensor> us, xs, ys;
    // 2. per test case: the nominal input and initial state, then the outputs of its realizations
    for (int64_t m = 0; m < n_m; ++m) {
        us.push_back(aux_nominal_input(sys.input_dim(), n_k, options, like, rng));
        xs.push_back(options.state_set ? (*options.state_set)->rand_point(1, rng).squeeze(0)
                                       : like.zeros_like());
        ys.push_back(aux_outputs(sys, problem, xs.back(), us.back(), n_s, options.p_extr, rng));
    }
    // 3. the suite
    return Trajectory(sys.input_dim() > 0 ? std::optional<Tensor>(Tensor::stack(us, 0))
                                          : std::nullopt,
                      Tensor::stack(xs, 0).reshape(Shape{n_m, 1, 1, sys.dim()}),
                      Tensor::stack(ys, 0), {}, sys.time_step());
}

Trajectory create_test_suite(const DiscDynamics &sys, const ReachProblem<> &problem, int64_t n_k,
                             int64_t n_m, int64_t n_s) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check(problem, n_k, n_m, n_s, TestSuiteOptions{});
    }

    // 1. the suite of the default options and a fresh generator
    Rng rng(kSeed);
    return create_test_suite(sys, problem, n_k, n_m, n_s, TestSuiteOptions{}, rng);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
