// neur_net_contr_sys_reach_poly - reach of a neural network controlled system from a polyZonotope
//
// The loop of reach from a polynomial zonotope: the sets keep the dependencies on the initial set
// through the network and the steps. Errors, specifications and the outputs are those of reach.
//
// Syntax:
//           R = sys.reach(X0_poly, U, t_final, options);
//           R = sys.reach(X0_poly, U, t_final, options, spec);
//           R = sys.reach(X0_poly, U, t_final, options, specs);
//
// Inputs:
//           sys - a plant with n states controlled by a neural network, with e external inputs
//           X0_poly - the initial set, a polynomial zonotope of dimension n
//           U - the set of the external inputs, a zonotope of dimension e; none exactly if e is 0
//           t_final - the time horizon, positive and finite
//           options - as of reach
//           spec - a specification that holds on a time window; optional
//           specs - a list of such specifications, all of which must hold
//
// Outputs:
//           R - the sets of the plant's states over the steps and at their ends
//
// The sets are those of CORALean's reachPolyTreesFloat, bit for bit at nearest: error_bound region
// is taken as loop, the step sizes of a period come from dt alone. CORALean proves the loop for
// networks of linear, relu, sigmoid and tanh layers at poly_method singh or regression with the
// extremum error, the other NnOptions at their defaults, and every linear_step but cora.
//
// See also: reach.cpp, simulate, verify

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the polynomial zonotope loop of CORA's reach as CORALean proves it
// (NeurNetContrSys.reachPolyTreesFloat_outer), in a file of its own
// CORA.cpp: coracpp/neurNetContrSys/reach_poly

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/error_bound.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/neur_net_contr_sys/private/priv_closed_loop.h"
#include "dynamics/nonlinear_sys/private/priv.h"

#include <cstdint>
#include <optional>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// What the loop does with polynomial zonotopes.
struct PolyZonotopeLoop {
    using Step = PolyNonlinearStep;

    /// The first step, with both sets reduced to zonotope_order.
    static Step first(const NonlinearSys &sys, const PolyZonotope &R0,
                      const std::optional<Zonotope> &U, const alg::Linearization &alg) {
        Step step = sys.init_reach(R0, U, alg);
        // this step reduces so that it keeps the zero independent generators
        if (priv_is_proven_poly_step(alg)) {
            step.time_interval = priv_poly_reduce_cora(step.time_interval, alg.zonotope_order);
            step.time_point = priv_poly_reduce_cora(step.time_point, alg.zonotope_order);
            return step;
        }
        step.time_interval = step.time_interval.reduce(alg.zonotope_order);
        step.time_point = step.time_point.reduce(alg.zonotope_order);
        return step;
    }

    /// The first n states of a set of the extended system.
    static PolyZonotope project(const PolyZonotope &P, int64_t n) {
        return {P.center().slice(0, 0, n), P.generators().slice(-1, 0, n),
                P.independent_generators().slice(-1, 0, n), P.exponents(), P.ids()};
    }

    /// The enclosing zonotope, for the checks.
    static Zonotope enclosure(const PolyZonotope &P) { return P.zonotope(); }
};
} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<PolyZonotope> NeurNetContrSys::reach(const PolyZonotope &X0,
                                              const std::optional<Zonotope> &U, double t_final,
                                              const ClosedLoopOptions &options,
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

ReachSet<PolyZonotope> NeurNetContrSys::reach(const PolyZonotope &X0,
                                              const std::optional<Zonotope> &U, double t_final,
                                              const ClosedLoopOptions &options,
                                              const TimedSpecifications &specs) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_closed_loop(*this, X0, U, t_final);
    }

    // 1. the options of the plant's algorithm
    validate_options(options.plant);
    // 2. the error by CORALean's loop: the region check does not apply to polynomial zonotopes
    ClosedLoopOptions proven = options;
    proven.plant.error_bound = alg::ErrorBound::loop;
    // 3. the reach with the start set and the specifications
    return priv_closed_loop<PolyZonotopeLoop>(*this, X0, U, t_final, proven, specs);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
