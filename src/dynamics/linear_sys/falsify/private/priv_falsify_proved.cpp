// priv_falsify_proved - whether a violation that a simulation shows is proved
//
// The times at which the simulated outputs violate a set, the clearest first, are handed to a proof
// (priv_refuted_run). For a linear system in continuous time it is the reach from the start state
// under the inputs of the run, once more with finer steps if the first shows nothing.
//
// Syntax:
//           ok = priv_falsify_proved(specs, eps, samples, prove);
//           ok = priv_falsify_proved(sys, problem, run, specs, grid);
//
// Inputs:
//           specs - the specifications
//           eps - the tolerance of the times
//           samples - the simulated outputs
//           prove - the proof of a violation of a set at a time
//           sys - a linear system
//           problem - the sets and the horizon
//           run - the initial state and the input
//           grid - the times of the outputs
//
// Outputs:
//           ok - whether a violation is proved, or only formulas are violated
//
// See also: falsify

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the certificate of falsify

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "dynamics/dynamics/private/priv_refuted_run.h"
#include "dynamics/linear_sys/falsify/private/priv_falsify.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <tuple>
#include <vector>

using cora::tensor::Expr;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A violation of a set at a time.
struct Violation {
    double robustness;
    std::size_t time;
    const FalsifySpec *spec;
};

/// The violations of the sets, the clearest first.
std::vector<Violation> aux_violations(const std::vector<FalsifySpec> &specs, double eps,
                                      const FalsifySamples &s) {
    std::vector<Violation> out;
    const std::size_t q = s.times.empty() ? 0 : s.ys.size() / s.times.size();
    for (std::size_t k = 0; k < s.times.size(); ++k) {
        const std::vector<double> y(s.ys.begin() + std::ptrdiff_t(k * q),
                                    s.ys.begin() + std::ptrdiff_t((k + 1) * q));
        for (const FalsifySpec &spec : specs) {
            const double r =
                spec.formula ? 0.0 : priv_falsify_robustness({spec}, s.times[k], eps, y);
            if (r < 0) {
                out.push_back({r, k, &spec});
            }
        }
    }
    // ties by the time, then by the place of the set in the list
    std::sort(out.begin(), out.end(), [](const Violation &a, const Violation &b) {
        return std::tie(a.robustness, a.time, a.spec) < std::tie(b.robustness, b.time, b.spec);
    });
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_falsify_proved(
    const std::vector<FalsifySpec> &specs, double eps, const FalsifySamples &samples,
    const std::function<bool(double t, std::size_t k, const RefutedSet &)> &prove) {
    // 1. the violations of sets
    const std::vector<Violation> all = aux_violations(specs, eps, samples);
    // 2. formulas are judged by the simulation
    if (all.empty()) {
        return true;
    }
    // 3. the three clearest
    const std::size_t tried = std::min<std::size_t>(3, all.size());
    return std::any_of(all.begin(), all.begin() + std::ptrdiff_t(tried), [&](const Violation &v) {
        return prove(samples.times[v.time], v.time, v.spec->set);
    });
}

bool priv_falsify_proved(const LinearSys &sys, const FalsifyProblem &problem, const FalsifyRun &run,
                         const std::vector<FalsifySpec> &specs, const FalsifyGrid &grid) {
    // 1. the output as expressions
    const int64_t n = sys.dim(), m = sys.input_dim();
    const std::vector<Expr> g = priv_affine_rows(sys.C(), sys.D(), sys.k(), n, m);
    // 2. the system as a nonlinear one
    const std::vector<Expr> f = priv_affine_rows(sys.A(), sys.B(), sys.c(), n, m);
    const NonlinearSys flow([&](const std::vector<Expr> &, const std::vector<Expr> &) { return f; },
                            n, m);
    // 3. the reach from the initial state up to the violation, or with finer steps
    const auto prove = [&](double t, std::size_t, const RefutedSet &set) {
        return std::ranges::any_of(std::array{1, 4}, [&](int finer) {
            return priv_refuted_run(
                flow, g,
                priv_held_run(flow, run.x0, run.tu.data(), run.u.data(), problem.t_start, t, finer),
                set);
        });
    };
    // 4. the violations that the simulation shows
    return priv_falsify_proved(specs, priv_time_tol(sys, problem),
                               priv_falsify_samples(sys, problem, run, grid), prove);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
