// priv_closed_loop - the loop over the control periods of a neural network controlled system
//
// Per control period [t, t + dt]: the network is enclosed over the current set X together with its
// input, and the extended system is reached from that joint set, the step size cut to the period.
// The step sizes of a period come from dt alone, the same in every period; the time of the sets
// that the theorems of CORALean take is their sum.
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
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/neur_net_contr_sys/private/priv_holds.h"
#include "dynamics/neur_net_contr_sys/private/priv_time_grid.h"
#include "global/exact_time.h"

#include <cmath>
#include <cstddef>
#include <exception>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {
// The steps of one period -------------------------------------------------------------------------

/// The times of the steps of a period from 0: its length is dt, or what is left of the horizon,
/// taken from t0 and t1 only if that is not dt, so that every whole period has the same steps.
inline std::vector<double> priv_period_grid(double t0, double t1, double dt, double h) {
    const double length = t1 - t0;
    return priv_time_grid(0.0, std::abs(length - dt) <= numerics::kStepCount * dt ? dt : length, h);
}

/// The size of step i: h itself, so that a period of whole steps has equal steps and no drift of
/// the differences of i h; a shorter last step only if h does not divide the period.
inline double priv_closed_loop_step(const std::vector<double> &t, std::size_t i, double h) {
    const double rest = t[i + 1] - t[i];
    return std::abs(rest - h) <= numerics::kStepCount * h ? h : rest;
}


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
/// the periods, the same in every whole period.
inline std::vector<ExactTime> priv_closed_loop_times(double period, double h, double t_final,
                                                     std::size_t steps) {
    std::vector<ExactTime> times{ExactTime()};
    const std::vector<double> periods = priv_time_grid(0.0, t_final, period);
    for (std::size_t p = 0; p + 1 < periods.size() && times.size() <= steps; ++p) {
        const std::vector<double> grid = priv_period_grid(periods[p], periods[p + 1], period, h);
        for (std::size_t i = 0; i + 1 < grid.size() && times.size() <= steps; ++i) {
            times.push_back(times.back() + priv_closed_loop_step(grid, i, h));
        }
    }
    return times;
}


// The loop ----------------------------------------------------------------------------------------

/// One control period: the network over X together with its input, then the steps of the period
/// (the last may be shorter), each projected to the plant's states and checked. Returns false at
/// a violation.
template <class Sets, class S>
bool priv_closed_loop_period(const NeurNetContrSys &sys, const S &X,
                             const std::optional<sets::Zonotope> &U,
                             const std::vector<double> &period, const ClosedLoopOptions &options,
                             const TimedSpecifications &specs, ReachSet<S> &R, ExactTime &now) {
    // the set of the pairs (x, N(x)) for x in X
    const S R0 = sys.network().evaluate_with_input(X, options.nn);
    // the steps of the period, from dt alone, and their times
    const std::vector<double> steps =
        priv_period_grid(period[0], period[1], sys.dt(), options.plant.time_step);
    std::vector<double> inner;
    inner.reserve(steps.size());
    for (const double t : steps) {
        inner.push_back(period[0] + t);
    }
    inner.back() = period[1];
    alg::Linearization alg = options.plant;
    std::optional<typename Sets::Step> step;
    for (std::size_t i = 0; i + 1 < inner.size(); ++i) {
        // the first step starts from the joint set, the others from the step before
        alg.time_step = priv_closed_loop_step(steps, i, options.plant.time_step);
        step = i == 0 ? Sets::first(sys.closed_loop(), R0, U, alg)
                      : sys.closed_loop().post(*step, U, alg);
        R.time_interval.push_back(Sets::project(step->time_interval, sys.dim()));
        R.time_point.push_back(Sets::project(step->time_point, sys.dim()));
        R.time.push_back(inner[i + 1]);
        // the sets of the step against the specifications
        const ExactTime end = now + alg.time_step, start = now;
        now = end;
        const std::size_t k = R.time_interval.size() - 1;
        for (const TimedSpecification &spec : specs) {
            if (!priv_holds_step(
                    spec, start, end, [&] { return Sets::enclosure(R.time_point[k]); },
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
    const std::vector<double> periods = priv_time_grid(0.0, t_final, sys.dt());
    ExactTime now;
    try {
        for (std::size_t p = 0; p + 1 < periods.size(); ++p) {
            if (!priv_closed_loop_period<Sets>(sys, X, U, {periods[p], periods[p + 1]}, options,
                                               specs, R, now)) {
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
