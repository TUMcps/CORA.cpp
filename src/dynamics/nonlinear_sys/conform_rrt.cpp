// conform_rrt - reachset conformance of a nonlinear system to reference states
//
// A case's sets are the steps of linearization with U + u(k) in the step k, each sample time
// time_step_divider steps. The sets at the sample times are reduced (Girard) to the order and
// checked with every realization. conform_rrt repeats: check; enlarge U for the first state that
// escapes.
//
// Syntax:
//           ConformCheck c = isconform_rrt(sys, suite, problem, options);
//           ConformResult r = conform_rrt(sys, suite, problem, options);
//
// Inputs:
//           sys - the abstract model
//           suite - the reference states and inputs
//           problem - initial_set and input_set
//           options - the options of the reach and of the enlargement
//
// Outputs:
//           c - whether the states lie in their sets, the deviations and flags
//           r - the problem with the enlarged input_set
//
// See also: conform_rrt.h

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/private/priv_conform_RRT.m
// CORA: contDynamics/@contDynamics/private/priv_isconform_RRT.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/conform_rrt.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The sets ----------------------------------------------------------------------------------------

/// The sizes of the suite: cases, realizations, sample times and states.
struct Sizes {
    int64_t M, S, K, n;
};

/// The sizes of a suite with states (M, S, K, n).
Sizes aux_sizes(const NonlinearSys &sys, const Trajectory &suite) {
    return {suite.x()->size(0), suite.x()->size(1), suite.x()->size(2), sys.dim()};
}

/// Raises if the suite, the problem or the options do not fit the system.
void aux_check_inputs(const NonlinearSys &sys, const Trajectory &suite,
                      const ReachProblem<> &problem, const ConformRrtOptions &o) {
    if (!suite.x() || suite.x()->ndim() != 4 || suite.x()->size(3) != sys.dim()) {
        CORA_FAIL(Error::wrong_value, std::string("the suite needs states (M, S, K, n)"));
    }
    const Sizes s = aux_sizes(sys, suite);
    if (!problem.initial_set || s.K < 2 || !(suite.time_step() > 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("needs an initial_set, two sample times and a time_step"));
    }
    if (sys.input_dim() > 0 &&
        (!problem.input_set || problem.input_set->dim() != sys.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch, std::string("input_set must be a set of the inputs"));
    }
    if (suite.u() && !(suite.u()->size(1) >= s.K - 1 && suite.u()->size(2) == sys.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch, std::string("u must be (M, K - 1 or K, m)"));
    }
    if (o.time_step_divider < 1 || o.post_processing_order < 1 || o.max_iterations < 1) {
        CORA_FAIL(Error::wrong_value, std::string("time_step_divider, post_processing_order and "
                                                  "max_iterations must be at least 1"));
    }
}

/// The sets at the sample times of case m.
std::vector<Zonotope> aux_sets(const NonlinearSys &sys, const Trajectory &suite,
                               const ReachProblem<> &problem, const ConformRrtOptions &o,
                               const Sizes &s, int64_t m) {
    alg::Linearization lin = o.reach;
    lin.time_step = suite.time_step() / o.time_step_divider;
    std::vector<Zonotope> sets{*problem.initial_set};
    std::optional<NonlinearStep> step;
    for (int64_t k = 0; k + 1 < s.K; ++k) {
        // U + u(k) over every step of the sample
        std::optional<Zonotope> U = problem.input_set;
        if (U && suite.u()) {
            U = *U + suite.u()->slice(0, m, m + 1).slice(1, k, k + 1).squeeze(0).squeeze(0);
        }
        for (int d = 0; d < o.time_step_divider; ++d) {
            step = step ? sys.post(*step, U, lin) : sys.init_reach(*problem.initial_set, U, lin);
        }
        sets.push_back(step->time_point.reduce("girard", o.post_processing_order));
    }
    return sets;
}

/// The first state outside its set: the sides of the box it leaves.
struct Escape {
    std::vector<int64_t> below, above;
};

/// The flags and deviations of all states, and the first escape.
struct Checked {
    ConformCheck check;
    std::optional<Escape> escape;
};

Checked aux_check(const NonlinearSys &sys, const Trajectory &suite, const ReachProblem<> &problem,
                  const ConformRrtOptions &o, const Sizes &s) {
    std::vector<Tensor> flags, deviations;
    Checked out;
    for (int64_t m = 0; m < s.M; ++m) {
        const std::vector<Zonotope> sets = aux_sets(sys, suite, problem, o, s, m);
        for (int64_t k = 0; k < s.K; ++k) {
            const Zonotope &Z = sets[std::size_t(k)];
            const Tensor x = suite.x()->slice(0, m, m + 1).slice(2, k, k + 1).squeeze(2).squeeze(0);
            const Tensor in = Z.contains(x, "exact", resolve_tol(std::nullopt, x.dtype())).tensor();
            flags.push_back(in.reshape(Shape{s.S}));
            deviations.push_back(x - Z.center());
            if (out.escape || in.min().item() > 0) {
                continue;
            }
            // the sides of the box that the first escaping realization leaves
            const std::vector<double> inside = in.data();
            const std::size_t j =
                std::size_t(std::find(inside.begin(), inside.end(), 0.0) - inside.begin());
            const Interval I = Z.interval();
            const std::vector<double> lo = I.inf().data(), hi = I.sup().data(), v = x.data();
            Escape e;
            for (int64_t i = 0; i < s.n; ++i) {
                const double xi = v[j * std::size_t(s.n) + std::size_t(i)];
                if (lo[std::size_t(i)] > xi) {
                    e.below.push_back(i);
                }
                if (hi[std::size_t(i)] < xi) {
                    e.above.push_back(i);
                }
            }
            out.escape = e;
        }
    }
    out.check.inside = Tensor::stack(flags, 0).reshape(Shape{s.M, s.K, s.S}).matrix_transpose();
    out.check.deviations =
        Tensor::stack(deviations, 0).reshape(Shape{s.M, s.K, s.S, s.n}).permute_dims({0, 2, 1, 3});
    out.check.conform = !out.escape;
    return out;
}

/// Raises if the increments of conform do not fit.
void aux_check_increments(const NonlinearSys &sys, const ConformRrtOptions &o) {
    const auto n = static_cast<std::size_t>(sys.dim());
    const bool ok =
        o.increment.size() == n && o.increment_index.size() == n &&
        std::all_of(o.increment.begin(), o.increment.end(), [](double v) { return v > 0; }) &&
        std::all_of(o.increment_index.begin(), o.increment_index.end(),
                    [&](int64_t i) { return i >= 0 && i < sys.input_dim(); });
    if (!ok) {
        CORA_FAIL(Error::wrong_value, std::string("conform needs a positive increment and an "
                                                  "input index per state"));
    }
    if (o.post_processing_order != 1) {
        CORA_FAIL(Error::wrong_value, std::string("conform needs post_processing_order 1, so "
                                                  "that a state leaves a box"));
    }
}


// Conformance -------------------------------------------------------------------------------------

/// The loop of conform_rrt.
ConformResult aux_enlarge_inputs(const NonlinearSys &sys, const Trajectory &suite,
                                 const ReachProblem<> &problem, const ConformRrtOptions &options) {
    // 1. the sizes
    const Sizes s = aux_sizes(sys, suite);
    // 2. enlarge U until every state lies in its set
    ReachProblem<> out = problem;
    const auto m = static_cast<std::size_t>(sys.input_dim());
    std::vector<double> times(m, 0.0);
    double width = 0;
    Checked c = aux_check(sys, suite, out, options, s);
    for (int it = 0; c.escape && it < options.max_iterations; ++it) {
        std::vector<double> lo(m, 0.0), hi(m, 0.0);
        const auto add = [&](int64_t dim, std::vector<double> &side, double sign) {
            const auto u = std::size_t(options.increment_index[std::size_t(dim)]);
            side[u] = sign * options.increment[std::size_t(dim)];
            times[u] += 1;
        };
        for (const int64_t i : c.escape->below) {
            add(i, lo, -1.0);
        }
        for (const int64_t i : c.escape->above) {
            add(i, hi, 1.0);
        }
        // a state outside by rounding alone has no side: no box would grow
        if (c.escape->below.empty() && c.escape->above.empty()) {
            break;
        }
        for (std::size_t u = 0; u < m; ++u) {
            width += hi[u] - lo[u];
        }
        const Tensor like = out.input_set->center();
        const auto size = static_cast<int64_t>(m);
        out.input_set = *out.input_set + Zonotope(Interval(Tensor::like(like, lo, {size}),
                                                           Tensor::like(like, hi, {size})));
        c = aux_check(sys, suite, out, options, s);
    }
    // 3. the enlarged sets
    ConformResult r;
    r.sets = out;
    const Tensor like = out.initial_set->center();
    r.cost = Tensor::like(like, {width}, {});
    r.scaling = Tensor::like(like, times, {static_cast<int64_t>(m)});
    r.deviations = c.check.deviations;
    r.feasible = c.check.conform;
    return r;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConformCheck isconform_rrt(const NonlinearSys &sys, const Trajectory &suite,
                           const ReachProblem<> &problem, const ConformRrtOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(sys, suite, problem, options);
    }

    // 1. the check of every state
    const Sizes s = aux_sizes(sys, suite);
    return aux_check(sys, suite, problem, options, s).check;
}

ConformResult conform_rrt(const NonlinearSys &sys, const Trajectory &suite,
                          const ReachProblem<> &problem, const ConformRrtOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(sys, suite, problem, options);
        aux_check_increments(sys, options);
    }

    // 1. enlarge U until the sets hold every state
    return aux_enlarge_inputs(sys, suite, problem, options);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
