// reach - an outer approximation of the reachable set of a neural network controlled system
//
// The sets enclose the states of the closed loop for x(0) in X0 and u_ext(t) in U, for t in [0,
// t_final]. Per control period [t, t + dt]: the network is enclosed over the current set X together
// with its input, the set of the pairs (x, N(x)) (NeuralNetwork::evaluate_with_input), and the
// extended system is reached from that set with the init_reach and post of the plant's algorithm,
// the step size cut to the period (the last step of a period may be shorter). The sets are
// projected to the plant's states; the set at the end of the period starts the next. After every
// step the set over it is checked against the specifications, and the run stops at a violation
// (R.violated), or when the sets of a step explode or leave the domain of the dynamics' functions
// (R.exploded), returning the sets so far.
//
// Raises Error::wrong_value if t_final is not positive and finite, an option is out of range, or U
// is given for a plant without external inputs or missing for one with them;
// Error::dimension_mismatch if X0 has another dimension than n.
//
// Syntax:
//           R = sys.reach(X0, U, t_final, options);
//           R = sys.reach(X0, U, t_final, options, spec);
//           R = sys.reach(X0_poly, U, t_final, options, spec);
//           R = sys.reach(X0, U, t_final, options, specs);
//
// Inputs:
//           sys - a plant with n states controlled by a neural network, with e external inputs
//           X0 - the initial set, a zonotope of dimension n
//           X0_poly - the initial set, a polynomial zonotope of dimension n
//           U - the set of the external inputs, a zonotope of dimension e; none exactly if e is 0
//           t_final - the time horizon, positive and finite
//           options - the plant's algorithm alg::Linearization (reads time_step, taylor_terms,
//             zonotope_order, tensor_order, error_order, intermediate_order, linear_step,
//             error_bound) and the network's options (NnOptions)
//           spec - a specification that holds on a time window; without a time, on the whole
//             horizon; optional
//           specs - a list of such specifications, all of which must hold
//
// Outputs:
//           R - time_interval[k] encloses the states over the k-th step and time_point[k] those at
//             its end, time[k] the step times, in the states of the plant; completed, violated and
//             exploded say how the run ended
//
// See also: simulate, verify, NonlinearSys::init_reach

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contDynamics/@neurNetContrSys/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/error_bound.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/neur_net_contr_sys/private/priv_holds.h"
#include "dynamics/neur_net_contr_sys/private/priv_time_grid.h"
#include "dynamics/nonlinear_sys/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <vector>

using namespace cora::sets;
using namespace cora::nn;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The size of step i: h itself, so that a period of whole steps has equal steps and no drift of
/// the differences of t0 + i h; a shorter last step only if h
/// does not divide the period.
double aux_step(const std::vector<double> &t, std::size_t i, double h) {
    const double rest = t[i + 1] - t[i];
    return std::abs(rest - h) <= numerics::kStepCount * h ? h : rest;
}


// The sets of the extended system -----------------------------------------------------------------

/// The first n states of a set of the extended system.
Zonotope aux_project(const Zonotope &Z, int64_t n) {
    return Zonotope((Z.center().expand_dims(-1).slice(-2, 0, n)).squeeze(-1),
                    (Z.generators().matrix_transpose().slice(-2, 0, n)).matrix_transpose());
}

PolyZonotope aux_project(const PolyZonotope &P, int64_t n) {
    return {P.center().slice(0, 0, n), P.generators().slice(-1, 0, n),
            P.independent_generators().slice(-1, 0, n), P.exponents(), P.ids()};
}

/// The set of the pairs (x, N(x)) for x in X.
Zonotope aux_joint(const NeuralNetwork &nn, const Zonotope &X, const NnOptions &options) {
    return nn.evaluate_with_input(X, options);
}

PolyZonotope aux_joint(const NeuralNetwork &nn, const PolyZonotope &X, const NnOptions &options) {
    return nn.evaluate_with_input(X, options);
}

/// The enclosing zonotope of a set, for the checks.
Zonotope aux_zonotope(const Zonotope &Z) { return Z; }
Zonotope aux_zonotope(const PolyZonotope &P) { return P.zonotope(); }


// The steps of the extended system ----------------------------------------------------------------

/// The first step, with both sets reduced to zonotope_order.
NonlinearStep aux_first(const NonlinearSys &sys, const Zonotope &R0,
                        const std::optional<Zonotope> &U, const alg::Linearization &alg) {
    NonlinearStep step = sys.init_reach(R0, U, alg);
    step.time_interval = step.time_interval.reduce(alg.zonotope_order);
    step.time_point = step.time_point.reduce(alg.zonotope_order);
    return step;
}

PolyNonlinearStep aux_first(const NonlinearSys &sys, const PolyZonotope &R0,
                            const std::optional<Zonotope> &U, const alg::Linearization &alg) {
    PolyNonlinearStep step = sys.init_reach(R0, U, alg);
    // this step reduces so that it keeps the zero independent generators
    if (alg.linear_step != alg::LinearStep::cora && alg.tensor_order == 2 &&
        alg.error_bound == alg::ErrorBound::loop) {
        step.time_interval = priv_poly_reduce_cora(step.time_interval, alg.zonotope_order);
        step.time_point = priv_poly_reduce_cora(step.time_point, alg.zonotope_order);
        return step;
    }
    step.time_interval = step.time_interval.reduce(alg.zonotope_order);
    step.time_point = step.time_point.reduce(alg.zonotope_order);
    return step;
}

/// The step after `step` (post reduces).
NonlinearStep aux_next(const NonlinearSys &sys, const NonlinearStep &step,
                       const std::optional<Zonotope> &U, const alg::Linearization &alg) {
    return sys.post(step, U, alg);
}

PolyNonlinearStep aux_next(const NonlinearSys &sys, const PolyNonlinearStep &step,
                           const std::optional<Zonotope> &U, const alg::Linearization &alg) {
    return sys.post(step, U, alg);
}


// The loop ----------------------------------------------------------------------------------------

/// Raises if the horizon is not positive and finite, the initial set has another dimension than
/// the system, or the input set is given without inputs or missing with them.
template <class S>
void aux_check_inputs(const NeurNetContrSys &sys, const S &X0, const std::optional<Zonotope> &U,
                      double t_final) {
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

/// The checks of the problem, for either kind of set.
template <class S>
void aux_validate(const NeurNetContrSys &sys, const S &X0, const std::optional<Zonotope> &U,
                  double t_final, const ClosedLoopOptions &options) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(sys, X0, U, t_final);
    }

    validate_options(options.plant);
}

/// One control period: the network over X together with its input, then the steps of the period
/// (the last may be shorter), each projected to the plant's states and checked. Returns false at
/// a violation.
template <class S, class Step>
bool aux_period(const NeurNetContrSys &sys, const S &X, const std::optional<Zonotope> &U,
                const std::vector<double> &period, const ClosedLoopOptions &options,
                const TimedSpecifications &specs, ReachSet<S> &R) {
    const S R0 = aux_joint(sys.network(), X, options.nn);
    const std::vector<double> inner = priv_time_grid(period[0], period[1], options.plant.time_step);
    alg::Linearization alg = options.plant;
    std::optional<Step> step;
    for (std::size_t i = 0; i + 1 < inner.size(); ++i) {
        // the first step starts from the joint set, the others from the step before
        alg.time_step = aux_step(inner, i, options.plant.time_step);
        step = i == 0 ? aux_first(sys.closed_loop(), R0, U, alg)
                      : aux_next(sys.closed_loop(), *step, U, alg);
        R.time_interval.push_back(aux_project(step->time_interval, sys.dim()));
        R.time_point.push_back(aux_project(step->time_point, sys.dim()));
        R.time.push_back(inner[i + 1]);
        // the set over the step against the specification
        for (const TimedSpecification &spec : specs) {
            if (!priv_holds(spec, aux_zonotope(R.time_interval.back()), inner[i], inner[i + 1])) {
                return false;
            }
        }
    }
    return true;
}

/// The loop over the control periods, for either kind of set.
template <class S, class Step>
ReachSet<S> aux_reach(const NeurNetContrSys &sys, S X, const std::optional<Zonotope> &U,
                      double t_final, const ClosedLoopOptions &options,
                      const TimedSpecifications &specs) {
    aux_validate(sys, X, U, t_final, options);
    ReachSet<S> R;
    R.time = {0.0};
    R.time_point.push_back(X);
    const std::vector<double> periods = priv_time_grid(0.0, t_final, sys.dt());
    try {
        for (std::size_t p = 0; p + 1 < periods.size(); ++p) {
            if (!aux_period<S, Step>(sys, X, U, {periods[p], periods[p + 1]}, options, specs, R)) {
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

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<Zonotope> NeurNetContrSys::reach(const Zonotope &X0, const std::optional<Zonotope> &U,
                                          double t_final, const ClosedLoopOptions &options,
                                          const std::optional<TimedSpecification> &spec) const {
    // check inputs
    InputChecks checks;

    // 1. one specification or none is a list of at most one
    return reach(X0, U, t_final, options,
                 spec ? TimedSpecifications{*spec} : TimedSpecifications{});
}

ReachSet<PolyZonotope> NeurNetContrSys::reach(const PolyZonotope &X0,
                                              const std::optional<Zonotope> &U, double t_final,
                                              const ClosedLoopOptions &options,
                                              const std::optional<TimedSpecification> &spec) const {
    // check inputs
    InputChecks checks;

    // 1. one specification or none is a list of at most one
    return reach(X0, U, t_final, options,
                 spec ? TimedSpecifications{*spec} : TimedSpecifications{});
}


// The lists of specifications ---------------------------------------------------------------------

ReachSet<Zonotope> NeurNetContrSys::reach(const Zonotope &X0, const std::optional<Zonotope> &U,
                                          double t_final, const ClosedLoopOptions &options,
                                          const TimedSpecifications &specs) const {
    // check inputs
    InputChecks checks;

    // 1. the reach with the start set and the specifications
    return aux_reach<Zonotope, NonlinearStep>(*this, X0, U, t_final, options, specs);
}

ReachSet<PolyZonotope> NeurNetContrSys::reach(const PolyZonotope &X0,
                                              const std::optional<Zonotope> &U, double t_final,
                                              const ClosedLoopOptions &options,
                                              const TimedSpecifications &specs) const {
    // check inputs
    InputChecks checks;

    // 1. the reach with the start set and the specifications
    return aux_reach<PolyZonotope, PolyNonlinearStep>(*this, X0, U, t_final, options, specs);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
