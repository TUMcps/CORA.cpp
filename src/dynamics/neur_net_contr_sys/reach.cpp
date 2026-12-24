// reach - an outer approximation of the reachable set of a neural network controlled system
//
// The sets enclose the states of the closed loop for x(0) in X0 and u_ext(t) in U, for t in [0,
// t_final]. Per control period [t, t + dt]: the network is enclosed over the current set X together
// with its input, the set of the pairs (x, N(x)) (NeuralNetwork::evaluate_with_input), and the
// extended system is reached from it with the plant's algorithm (init_reach, post). The horizon is
// cut into whole periods and what is left, and each into steps of about time_step whose sizes add
// up exactly (a last step may be shorter). The sets are projected to the plant's states; the set at
// the end of the period starts the next. After every step the set over it is checked against the
// specifications, and the run stops at a violation (R.violated), or when the sets of a step explode
// or leave the domain of the dynamics' functions (R.exploded), returning the sets so far.
//
// Raises Error::wrong_value if t_final is not positive and finite, an option is out of range, or U
// is given for a plant without external inputs or missing for one with them;
// Error::dimension_mismatch if X0 has another dimension than n.
//
// Syntax:
//           R = sys.reach(X0, U, t_final, options);
//           R = sys.reach(X0, U, t_final, options, spec);
//           R = sys.reach(X0, U, t_final, options, specs);
//           R = sys.reach(X0_poly, U, t_final, options, spec);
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
// See also: neur_net_contr_sys_reach_poly.cpp, simulate, verify, NonlinearSys::init_reach

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contDynamics/@neurNetContrSys/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/neur_net_contr_sys/private/priv_closed_loop.h"

#include <cstdint>
#include <optional>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// What the loop does with zonotopes.
struct ZonotopeLoop {
    using Step = NonlinearStep;

    /// The first step, with both sets reduced to zonotope_order.
    static Step first(const NonlinearSys &sys, const Zonotope &R0, const std::optional<Zonotope> &U,
                      const alg::Linearization &alg) {
        Step step = sys.init_reach(R0, U, alg);
        step.time_interval = step.time_interval.reduce(alg.zonotope_order);
        step.time_point = step.time_point.reduce(alg.zonotope_order);
        return step;
    }

    /// The first n states of a set of the extended system.
    static Zonotope project(const Zonotope &Z, int64_t n) {
        return Zonotope((Z.center().expand_dims(-1).slice(-2, 0, n)).squeeze(-1),
                        (Z.generators().matrix_transpose().slice(-2, 0, n)).matrix_transpose());
    }

    /// The enclosing zonotope, for the checks.
    static Zonotope enclosure(const Zonotope &Z) { return Z; }
};
} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<Zonotope> NeurNetContrSys::reach(const Zonotope &X0, const std::optional<Zonotope> &U,
                                          double t_final, const ClosedLoopOptions &options,
                                          const std::optional<TimedSpecification> &spec) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_closed_loop(*this, X0, U, t_final);
    }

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
    if (checks.on()) {
        priv_check_closed_loop(*this, X0, U, t_final);
    }

    // 1. the options of the plant's algorithm
    validate_options(options.plant);
    // 2. the reach with the start set and the specifications
    return priv_closed_loop<ZonotopeLoop>(*this, X0, U, t_final, options, specs);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
