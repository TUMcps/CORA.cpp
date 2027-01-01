// conform_gray - grey-box conformance of a discrete-time system
//
// The cost of a point p is that of the white-box synthesis ("graySim"), or the deviation of the
// measurements from the outputs of the nominal run from the centers of R0 and U ("graySeq": the
// largest over the realizations; "grayLS": their root mean square), summed over cases, time points
// and outputs. The last step is the synthesis at the best p.
//
// Syntax:
//           ConformGrayResult r = conform_gray(sys, test_suite, problem);
//           ConformGrayResult r = conform_gray(sys, test_suite, problem, options);
//           ConformGrayResult r = conform_gray(sys, test_suite, problem, options, alg);
//           ConformGrayResult r = conform_gray(nonlinear_sys, test_suite, problem, options, alg);
//
// Inputs:
//           sys - the system whose parameters are the centers of its sets, a LinearSysDT
//           test_suite - the test cases
//           problem - the sets and t_final of conform
//           options - optional; the type, the parameters and their bounds, default: graySim
//           alg - optional; the conformance algorithm, default: alg::ConformWhite
//           nonlinear_sys - a NonlinearSysDT in place of sys
//
// Outputs:
//           r - the parameters, the conformant sets and the evaluations
//
// See also: conform_gray.h, conf_synth_gray.cpp
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5), 2026.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@contDynamics/private/priv_conform_gray.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys_dt/conform_gray.h"
#include "cora/dynamics/dynamics/algorithms/conform.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/private/priv_compass_search.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The cost ----------------------------------------------------------------------------------------

/// Raises if the options do not fit each other and the suite.
void aux_check_inputs(const Trajectory &suite, const ReachProblem<> &problem,
                      const ConformGrayOptions &o) {
    if (o.type != "graySim" && o.type != "graySeq" && o.type != "grayLS") {
        CORA_FAIL(Error::wrong_value, "type must be graySim, graySeq or grayLS, got " + o.type);
    }
    if (o.p0.has_value() != static_cast<bool>(o.set_p)) {
        CORA_FAIL(Error::wrong_value, std::string("give p0 and set_p together, or neither"));
    }
    if (!problem.initial_set) {
        CORA_FAIL(Error::wrong_value, std::string("the problem needs an initial_set"));
    }
    if (!suite.x() || !suite.y()) {
        CORA_FAIL(Error::wrong_value, std::string("the test suite needs states and outputs"));
    }
    if (!(o.cp_lim > 0) || o.max_evaluations < 1) {
        CORA_FAIL(Error::wrong_value, std::string("cp_lim and max_evaluations must be positive"));
    }
}

/// The centers of R0 and U, the default parameters.
std::vector<double> aux_centers(const ReachProblem<> &problem) {
    std::vector<double> p = problem.initial_set->center().data();
    if (problem.input_set) {
        const std::vector<double> u = problem.input_set->center().data();
        p.insert(p.end(), u.begin(), u.end());
    }
    return p;
}

/// The problem with the centers of R0 and U set to p.
ReachProblem<> aux_set_centers(const std::vector<double> &p, const ReachProblem<> &problem) {
    ReachProblem<> out = problem;
    const Zonotope &R0 = *problem.initial_set;
    const Tensor like = R0.center();
    const auto n = static_cast<std::ptrdiff_t>(like.size(0));
    out.initial_set =
        Zonotope(Tensor::like(like, {p.begin(), p.begin() + n}, {n}), R0.generators());
    if (problem.input_set) {
        const auto m = static_cast<std::ptrdiff_t>(problem.input_set->dim());
        out.input_set = Zonotope(Tensor::like(like, {p.begin() + n, p.end()}, {m}),
                                 problem.input_set->generators());
    }
    return out;
}

/// The outputs (K, p) of the nominal run of test case m from the centers of the sets.
Tensor aux_nominal(const LinearSysDT &sys, const Tensor &x0, const std::optional<Tensor> &u,
                   int64_t K) {
    const GeneralOutputModel G = sys.general_output_model(
        K, x0.expand_dims(0), u ? std::optional(u->expand_dims(0)) : std::nullopt);
    return G.y->squeeze(0);
}

/// The same for a nonlinear system, by simulation.
Tensor aux_nominal(const NonlinearSysDT &sys, const Tensor &x0, const std::optional<Tensor> &u,
                   int64_t K) {
    SimulationProblem s{.initial_state = x0.expand_dims(0),
                        .t_final = double(K - 1) * sys.time_step(),
                        .with_output = true};
    if (u) {
        std::vector<Tensor> signal;
        signal.reserve(std::size_t(u->size(0)));
        for (int64_t k = 0; k < u->size(0); ++k) {
            signal.push_back(u->slice(0, k, k + 1).squeeze(0));
        }
        s.input_signal = signal;
    }
    return sys.simulate(s).y()->squeeze(0).squeeze(0);
}

/// The deviation of the measurements from the nominal outputs at the sets of p.
template <class Sys>
double aux_deviation(const Sys &sys, const Trajectory &suite, const ReachProblem<> &problem,
                     bool squares) {
    const Tensor &x = *suite.x(), &y = *suite.y();
    const int64_t M = y.size(0), K = y.size(2);
    double cost = 0;
    for (int64_t m = 0; m < M; ++m) {
        const Tensor x0 =
            x.slice(0, m, m + 1).slice(1, 0, 1).slice(2, 0, 1).squeeze(0).squeeze(0).squeeze(0) +
            problem.initial_set->center();
        std::optional<Tensor> u;
        if (suite.u()) {
            u = suite.u()->slice(0, m, m + 1).squeeze(0);
        }
        if (problem.input_set) {
            const Tensor c = problem.input_set->center().expand_dims(0);
            u = u ? *u + c : c.broadcast_to(Shape{K, c.size(1)});
        }
        // the deviations of every realization (S, K, p)
        const Tensor e =
            y.slice(0, m, m + 1).squeeze(0) - aux_nominal(sys, x0, u, K).expand_dims(0);
        const Tensor per = squares ? e.multiply(e).sum(0).divide(e.full_like({}, double(e.size(0))))
                                   : e.abs().max(0);
        cost += (squares ? per.sqrt() : per).sum().item();
    }
    return cost;
}


// The search --------------------------------------------------------------------------------------

/// The search over the parameters, then the synthesis at the best ones.
template <class Sys>
ConformGrayResult aux_conform_gray(const Sys &sys, const Trajectory &suite,
                                   const ReachProblem<> &problem, const ConformGrayOptions &o,
                                   const alg::Conform &alg) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(suite, problem, o);
    }
    // 1. the parameters and their box
    const auto set_p = o.set_p ? o.set_p : aux_set_centers;
    const std::vector<double> p0 = o.p0 ? *o.p0 : aux_centers(problem);
    std::vector<double> lower, upper;
    for (const double v : p0) {
        lower.push_back(v - o.cp_lim);
        upper.push_back(v + o.cp_lim);
    }
    // 2. the search for the least cost; a synthesis that fails costs infinity
    std::vector<double> best = p0;
    double least = std::numeric_limits<double>::infinity();
    const auto improves = [&](const std::vector<double> &p) {
        double cost = std::numeric_limits<double>::infinity();
        try {
            if (o.type == "graySim") {
                const ConformResult r = sys.conform(suite, set_p(p, problem), alg);
                cost = r.feasible ? r.cost.item() : cost;
            } else {
                cost = aux_deviation(sys, suite, set_p(p, problem), o.type == "grayLS");
            }
        } catch (const Error &) {
            return false; // a point without a cost
        }
        if (cost < least) {
            least = cost;
            best = p;
            return true;
        }
        return false;
    };
    const int evaluations =
        priv_compass_search(p0, lower, upper, std::min(1.0, o.cp_lim), numerics::kHorizonMatch / 8,
                            o.max_evaluations, improves);
    // 3. the sets at the best parameters
    return {best, sys.conform(suite, set_p(best, problem), alg), evaluations};
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConformGrayResult conform_gray(const LinearSysDT &sys, const Trajectory &test_suite,
                               const ReachProblem<> &problem, const ConformGrayOptions &options,
                               const alg::Conform &alg) {
    // 1. the search and the synthesis
    return aux_conform_gray(sys, test_suite, problem, options, alg);
}

ConformGrayResult conform_gray(const NonlinearSysDT &sys, const Trajectory &test_suite,
                               const ReachProblem<> &problem, const ConformGrayOptions &options,
                               const alg::Conform &alg) {
    // 1. the search and the synthesis
    return aux_conform_gray(sys, test_suite, problem, options, alg);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
