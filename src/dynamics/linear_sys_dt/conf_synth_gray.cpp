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
// Last update:   ---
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
    int evaluations = 0;

    /// Whether the point x lowers the least cost; a system without a synthesis costs infinity.
    bool evaluate(const std::vector<double> &x) {
        const std::vector<double> q = aux_parameters(p, x);
        ++evaluations;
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

/// Compass search: move along one parameter while the cost falls, else halve the step.
void aux_search(Search &search, std::vector<double> x) {
    search.evaluate(x);
    for (double step = 0.25;
         step > numerics::kHorizonMatch / 8 && search.evaluations < search.p.max_evaluations;) {
        bool moved = false;
        for (std::size_t i = 0; i < x.size() && !moved; ++i) {
            for (const double s : {step, -step}) {
                std::vector<double> y = x;
                y[i] = std::min(1.0, std::max(0.0, y[i] + s));
                if (y[i] != x[i] && search.evaluations < search.p.max_evaluations &&
                    search.evaluate(y)) {
                    x = std::move(y);
                    moved = true;
                    break;
                }
            }
        }
        step = moved ? step : step / 2;
    }
}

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
    aux_search(search, aux_start(p));
    // 2. some parameters must have a feasible synthesis
    if (!search.best) {
        CORA_FAIL(Error::solver_issue,
                  std::string("no parameters in the bounds have a feasible synthesis"));
    }
    // 3. the system of the least cost
    search.best->evaluations = search.evaluations;
    return *search.best;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
