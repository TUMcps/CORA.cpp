// priv_closed_loop - the loop over the control periods of a neural network controlled system
//
// Per control period [t, t + dt]: the network is enclosed over the current set X together with its
// input, and the extended system is reached from that joint set. Every step runs with its own size
// (priv_period_steps): the sizes of a period add up to dt exactly and those of all to t_final, the
// last period cut there, as the theorems of CORALean ask.
// The sets are projected to the plant's states, the set at the end of the period starts the next,
// and the set over every step is checked against the specifications. The loop is the same for
// zonotopes and polynomial zonotopes; what depends on the kind of set is given by Sets.
//
// Syntax:
//           ReachSet<S> R = priv_closed_loop<Sets>(sys, X0, U, t_final, options, specs);
//
// Inputs:
//           Sets - the type Step of a step of the extended system, and the static functions
//             first(sys, R0, U, alg), project(X, n) and enclosure(X)
//           sys - the plant controlled by a neural network
//           X0 - the initial set, a zonotope or a polynomial zonotope
//           U - the set of the external inputs, if the plant has any
//           t_final - the time horizon
//           options - the options of the plant's algorithm and of the network
//           specs - the specifications, all of which must hold
//
// Outputs:
//           R - the sets of the plant's states
//
// See also: reach.cpp, neur_net_contr_sys_reach_poly.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contDynamics/@neurNetContrSys/reach.m
// CORA.cpp: coracpp/neurNetContrSys/reach_poly

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/neur_net_contr_sys/private/priv_holds.h"
#include "dynamics/neur_net_contr_sys/private/priv_time_grid.h"
#include "global/exact_time.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {
/// Raises if the horizon is not positive and finite, the initial set has another dimension than
/// the system, or the input set is given without inputs or missing with them.
template <class S>
void priv_check_closed_loop(const NeurNetContrSys &sys, const S &X0,
                            const std::optional<sets::Zonotope> &U, double t_final) {
    if (!(t_final > 0 && t_final < 1e300)) {
        CORA_FAIL(Error::wrong_value,
                  "t_final must be positive and finite, got " + std::to_string(t_final));
    }
    if (!(X0.dim() == sys.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the initial set has the dimension " +
                                                 std::to_string(X0.dim()) + ", the system " +
                                                 std::to_string(sys.dim()));
    }
    if (!(bool(U) == (sys.num_external_inputs() > 0))) {
        CORA_FAIL(Error::wrong_value,
                  "the system has " + std::to_string(sys.num_external_inputs()) +
                      " external inputs; the input set must be given exactly then");
    }
}


/// The times of the sets of a run of `steps` steps from 0, exact: the sums of the step sizes of
/// the periods (priv_period_steps).
inline std::vector<ExactTime> priv_closed_loop_times(double period, double h, double t_final,
                                                     std::size_t steps) {
    std::vector<ExactTime> times{ExactTime()};
    const PeriodSteps grid = priv_period_steps(period, t_final, h);
    const std::int64_t periods = grid.whole + (grid.rest.empty() ? 0 : 1);
    for (std::int64_t p = 0; p < periods && times.size() <= steps; ++p) {
        for (const double size : p < grid.whole ? grid.step : grid.rest) {
            if (times.size() <= steps) {
                times.push_back(times.back() + size);
            }
        }
    }
    return times;
}


// The loop ----------------------------------------------------------------------------------------

// Zonotopes ---------------------------------------------------------------------------------------

/// What the loop does with zonotopes.
struct ZonotopeLoop {
    using Step = NonlinearStep;

    /// The first step, with both sets reduced to zonotope_order.
    static Step first(const NonlinearSys &sys, const sets::Zonotope &R0,
                      const std::optional<sets::Zonotope> &U, const alg::Linearization &alg) {
        Step step = sys.init_reach(R0, U, alg);
        step.time_interval = step.time_interval.reduce(alg.zonotope_order);
        step.time_point = step.time_point.reduce(alg.zonotope_order);
        return step;
    }

    /// The first n states of a set of the extended system.
    static sets::Zonotope project(const sets::Zonotope &Z, int64_t n) {
        return sets::Zonotope(
            (Z.center().expand_dims(-1).slice(-2, 0, n)).squeeze(-1),
            (Z.generators().matrix_transpose().slice(-2, 0, n)).matrix_transpose());
    }

    /// The enclosing zonotope, for the checks.
    static sets::Zonotope enclosure(const sets::Zonotope &Z) { return Z; }
};


/// One control period from `start` to `end`: the network over X together with its input, then
/// the steps of the sizes `steps`, each projected to the plant's states and checked. Returns false
/// at a violation.
template <class Sets, class S>
bool priv_closed_loop_period(const NeurNetContrSys &sys, const S &X,
                             const std::optional<sets::Zonotope> &U,
                             const std::vector<double> &steps, double start, double end,
                             const ClosedLoopOptions &options, const TimedSpecifications &specs,
                             ReachSet<S> &R, ExactTime &now) {
    // the set of the pairs (x, N(x)) for x in X
    const S R0 = sys.network().evaluate_with_input(X, options.nn);
    alg::Linearization alg = options.plant;
    std::optional<typename Sets::Step> step;
    double offset = 0;
    for (std::size_t i = 0; i < steps.size(); ++i) {
        // each step has its own size; the first starts from the joint set, the others follow
        alg.time_step = steps[i];
        offset += steps[i];
        step = i == 0 ? Sets::first(sys.closed_loop(), R0, U, alg)
                      : sys.closed_loop().post(*step, U, alg);
        R.time_interval.push_back(Sets::project(step->time_interval, sys.dim()));
        R.time_point.push_back(Sets::project(step->time_point, sys.dim()));
        R.time.push_back(i + 1 < steps.size() ? start + offset : end);
        // the sets of the step against the specifications
        const ExactTime to = now + alg.time_step, from = now;
        now = to;
        const std::size_t k = R.time_interval.size() - 1;
        for (const TimedSpecification &spec : specs) {
            if (!priv_holds_step(
                    spec, from, to, [&] { return Sets::enclosure(R.time_point[k]); },
                    [&] { return Sets::enclosure(R.time_interval[k]); },
                    [&] { return Sets::enclosure(R.time_point[k + 1]); })) {
                return false;
            }
        }
    }
    return true;
}

/// The loop over the control periods, for either kind of set.
template <class Sets, class S>
ReachSet<S> priv_closed_loop(const NeurNetContrSys &sys, S X,
                             const std::optional<sets::Zonotope> &U, double t_final,
                             const ClosedLoopOptions &options, const TimedSpecifications &specs) {
    ReachSet<S> R;
    R.time = {0.0};
    R.time_point.push_back(X);
    ExactTime now;
    try {
        const PeriodSteps grid = priv_period_steps(sys.dt(), t_final, options.plant.time_step);
        const std::int64_t periods = grid.whole + (grid.rest.empty() ? 0 : 1);
        for (std::int64_t p = 0; p < periods; ++p) {
            if (!priv_closed_loop_period<Sets>(
                    sys, X, U, p < grid.whole ? grid.step : grid.rest, double(p) * sys.dt(),
                    p + 1 < periods ? double(p + 1) * sys.dt() : t_final, options, specs, R, now)) {
                R.violated = true;
                R.completed = false;
                return R;
            }
            // the set at the end of the period starts the next
            X = R.time_point.back();
        }
    } catch (const Error &e) {
        // the sets so far are returned when they explode, or leave a domain (tan at a pole)
        if (e.id() != Error::reach_set_explosion && e.id() != Error::out_of_domain) {
            std::rethrow_exception(std::current_exception());
        }
        R.exploded = true;
        R.completed = false;
    }
    return R;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
