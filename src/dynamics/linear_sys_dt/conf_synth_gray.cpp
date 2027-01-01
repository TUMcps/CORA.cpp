// conf_synth_gray - grey-box conformance synthesis by a compass search over the parameters
//
// Every candidate is the cost of a conformance synthesis of its system; a system whose synthesis
// raises or is infeasible costs infinity. Raises Error::wrong_value for bounds that are not finite
// and ordered, a free position outside p0, or a start outside the bounds, and Error::solver_issue
// if no candidate has a feasible synthesis.
//
// Syntax:
//           ConfSynthGray r = conf_synth_gray(sys_of_p, test_suite, problem, p);
//           ConfSynthGray r = conf_synth_gray(sys_of_p, test_suite, problem, p, alg);
//
// Inputs:
//           sys_of_p - the system of the parameters
//           test_suite - the test cases
//           problem - the sets and t_final of conform
//           p - the parameters, the free positions and their bounds
//           alg - the conformance algorithm; optional, default: alg::ConformWhite
//
// Outputs:
//           r - the parameters, the system, the conformant sets and the evaluations
//
// See also: LinearSysDT::conform
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5), 2026.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearSysDT/confSynth_gray.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys_dt/conf_synth_gray.h"
#include "cora/dynamics/dynamics/algorithms/conform.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/linear_sys_dt/private/priv_compass_search.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the parameters do not fit each other.
void aux_check_inputs(const GrayParameters &p) {
    bool ok = p.lb.size() == p.free.size() && p.ub.size() == p.free.size() && !p.free.empty() &&
              p.max_evaluations >= 1;
    for (std::size_t i = 0; ok && i < p.free.size(); ++i) {
        const int64_t k = p.free[i];
        ok = k >= 0 && std::size_t(k) < p.p0.size() && std::isfinite(p.lb[i]) &&
             std::isfinite(p.ub[i]) && p.lb[i] < p.ub[i] && p.p0[std::size_t(k)] >= p.lb[i] &&
             p.p0[std::size_t(k)] <= p.ub[i];
    }
    if (!ok) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the free positions must be in p0, with finite bounds lb < ub that "
                              "hold their start, and max_evaluations positive"));
    }
}

/// The parameters at the point x of the unit box of the free ones.
std::vector<double> aux_parameters(const GrayParameters &p, const std::vector<double> &x) {
    std::vector<double> out = p.p0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        out[std::size_t(p.free[i])] = p.lb[i] + x[i] * (p.ub[i] - p.lb[i]);
    }
    return out;
}

/// The synthesis of the system of a point of the unit box, kept if it is the cheapest so far.
struct Search {
    const std::function<LinearSysDT(const std::vector<double> &)> &sys_of_p;
    const Trajectory &suite;
    const ReachProblem<> &problem;
    const GrayParameters &p;
    const alg::Conform &alg;
    std::optional<ConfSynthGray> best = std::nullopt;
    double least = std::numeric_limits<double>::infinity();

    /// Whether the point x lowers the least cost; a system without a synthesis costs infinity.
    bool evaluate(const std::vector<double> &x) {
        const std::vector<double> q = aux_parameters(p, x);
        try {
            LinearSysDT sys = sys_of_p(q);
            ConformResult r = sys.conform(suite, problem, alg);
            const double cost =
                r.feasible ? r.cost.item() : std::numeric_limits<double>::infinity();
            if (cost < least) {
                least = cost;
                best.emplace(ConfSynthGray{q, std::move(sys), std::move(r), 0});
                return true;
            }
        } catch (const Error &) {
            return false; // a system without a synthesis costs infinity
        }
        return false;
    }
};

/// The start of the free parameters, scaled to [0, 1].
std::vector<double> aux_start(const GrayParameters &p) {
    std::vector<double> x;
    x.reserve(p.free.size());
    for (std::size_t i = 0; i < p.free.size(); ++i) {
        x.push_back((p.p0[std::size_t(p.free[i])] - p.lb[i]) / (p.ub[i] - p.lb[i]));
    }
    return x;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConfSynthGray
conf_synth_gray(const std::function<LinearSysDT(const std::vector<double> &)> &sys_of_p,
                const Trajectory &test_suite, const ReachProblem<> &problem,
                const GrayParameters &p, const alg::Conform &alg) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p);
    }
    // 1. the search from the start, over the free parameters
    Search search{sys_of_p, test_suite, problem, p, alg};
    const std::vector<double> lower(p.free.size(), 0.0), upper(p.free.size(), 1.0);
    const int evaluations = priv_compass_search(
        aux_start(p), lower, upper, 0.25, numerics::kHorizonMatch / 8, p.max_evaluations,
        [&](const std::vector<double> &x) { return search.evaluate(x); });
    // 2. some parameters must have a feasible synthesis
    if (!search.best) {
        CORA_FAIL(Error::solver_issue,
                  std::string("no parameters in the bounds have a feasible synthesis"));
    }
    // 3. the system of the least cost
    search.best->evaluations = evaluations;
    return *search.best;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
