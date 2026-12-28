// priv_guard_intersect_pancake - the start set of a crossing flattened, then taken across the guard
//
// The flow (a'x - d) / D f(x, u), with the largest distance D of the start set from the guard, has
// the runs of f, only slower the closer they are to the hyperplane a'x = d, which they never reach.
// Its sets are flat after some steps. The next step of f itself is made just long enough to end
// beyond the hyperplane, by a bisection of its length, so that the set over it holds every
// crossing.
//
// Syntax:
//           Set S = priv_guard_intersect_pancake(loc, K, guard, U_state, method);
//
// Inputs:
//           loc - the location
//           K - the crossing: the set before it and the step size
//           guard - the guard, a hyperplane
//           U_state - the input set of the flow (priv_state_input)
//           method - the options of alg::Pancake
//
// Outputs:
//           S - the enclosure on the guard, a zonotope
//
// See also: priv_guard_intersect, NonlinearSys::init_reach
//
// References:
//    [1] S. Bak, S. Bogomolov, M. Althoff. "Time-triggered conversion of guards for reachability
//        analysis of hybrid automata", FORMATS 2017.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@location/guardIntersect_pancake.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/pancake.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The side ----------------------------------------------------------------------------------------

/// The hyperplane a'x = d with the start set on the side a'x > d.
struct Side {
    std::vector<double> a;
    double d;
};

/// The least and the largest a'x - d over the zonotope.
std::pair<double, double> aux_distance(const Zonotope &X, const Side &side) {
    const Tensor row = Tensor::like(X.center(), side.a, {1, int64_t(side.a.size())});
    const Interval I = X.linear_map(row).interval();
    return {I.inf().item() - side.d, I.sup().item() - side.d};
}

/// The side of the center of the start set.
Side aux_side(const Zonotope &X, const Polytope &guard) {
    const auto [normal, d] = priv_hyperplane(guard);
    const Side side{normal.data(), d}, other{(normal * -1.0).data(), -d};
    return aux_distance(Zonotope(X.center(), X.center().zeros_like({0, X.dim()})), side).first >= 0
               ? side
               : other;
}


// The slowed flow ---------------------------------------------------------------------------------

/// The components of the flow at x and u, on the variables given.
std::vector<tensor::Expr> aux_flow(const Location &loc, const std::vector<tensor::Expr> &x,
                                   const std::vector<tensor::Expr> &u) {
    if (const auto *sys = std::get_if<NonlinearSys>(&loc.flow())) {
        return sys->expressions();
    }
    const std::vector<double> A = std::get<LinearSys>(loc.flow()).A().data();
    std::vector<tensor::Expr> f;
    for (std::size_t i = 0; i < x.size(); ++i) {
        // x' = A x + u with u in B U + c
        tensor::Expr row = u[i];
        for (std::size_t j = 0; j < x.size(); ++j) {
            row = row + A[i * x.size() + j] * x[j];
        }
        f.push_back(row);
    }
    return f;
}

/// The flow times (a'x - d) / largest.
NonlinearSys aux_slowed(const Location &loc, const Side &side, double largest) {
    if (std::holds_alternative<LinParamSys>(loc.flow())) {
        CORA_FAIL(Error::not_supported,
                  std::string("the guard intersection pancake is only for the flows LinearSys and "
                              "NonlinearSys"));
    }
    const bool linear = std::holds_alternative<LinearSys>(loc.flow());
    const auto slowed = [&](const std::vector<tensor::Expr> &x,
                            const std::vector<tensor::Expr> &u) {
        tensor::Expr factor(-side.d / largest);
        for (std::size_t i = 0; i < x.size(); ++i) {
            factor = factor + side.a[i] / largest * x[i];
        }
        std::vector<tensor::Expr> f = aux_flow(loc, x, u);
        for (tensor::Expr &fi : f) {
            fi = factor * fi;
        }
        return f;
    };
    return NonlinearSys(slowed, loc.dim(), linear ? loc.dim() : loc.input_dim());
}

/// The set at the end of the last step of the slowed flow that does not touch the hyperplane.
Zonotope aux_flattened(const NonlinearSys &slowed, const HyperplaneCrossing &K,
                       const Zonotope &U_state, const Side &side, const alg::Pancake &method) {
    const alg::Linearization options{.time_step = K.time_step,
                                     .taylor_terms = method.taylor_terms,
                                     .zonotope_order = method.zonotope_order,
                                     .tensor_order = method.tensor_order,
                                     .error_order = method.error_order,
                                     .intermediate_order = method.intermediate_order};
    const std::optional<Zonotope> U =
        slowed.input_dim() > 0 ? std::optional(U_state) : std::nullopt;
    Zonotope flat = K.start;
    std::optional<NonlinearStep> step;
    for (int k = 0; k < method.steps; ++k) {
        step = step ? slowed.post(*step, U, options) : slowed.init_reach(K.start, U, options);
        if (aux_distance(step->time_interval, side).first <= 0) {
            break;
        }
        flat = step->time_point;
    }
    return flat;
}


// The step across ---------------------------------------------------------------------------------

/// One step of the flow from the set: the set over it and the one at its end.
std::pair<Zonotope, Zonotope> aux_step(const Location &loc, const Zonotope &X,
                                       const Zonotope &U_state, double dt,
                                       const alg::Pancake &method) {
    if (const auto *sys = std::get_if<NonlinearSys>(&loc.flow())) {
        const NonlinearStep step =
            sys->init_reach(X, sys->input_dim() > 0 ? std::optional(U_state) : std::nullopt,
                            alg::Linearization{.time_step = dt,
                                               .taylor_terms = method.taylor_terms,
                                               .zonotope_order = method.zonotope_order,
                                               .tensor_order = method.tensor_order,
                                               .error_order = method.error_order,
                                               .intermediate_order = method.intermediate_order});
        return {step.time_interval, step.time_point};
    }
    const Tensor &A = std::get<LinearSys>(loc.flow()).A();
    const ReachSet<> R = LinearSys(A, A.eye_like(A.size(0)))
                             .reach({.initial_set = X, .input_set = U_state, .t_final = dt},
                                    alg::Standard{.time_step = dt,
                                                  .taylor_terms = method.taylor_terms,
                                                  .zonotope_order = method.zonotope_order});
    return {R.time_interval.front(), R.time_point.back()};
}

/// The set over a step that ends beyond the hyperplane: the length grows by dt until it does, and
/// ten bisections shorten it.
Zonotope aux_step_across(const Location &loc, const Zonotope &flat, const Zonotope &U_state,
                         double dt, const Side &side, const alg::Pancake &method) {
    double low = 0, high = dt, last = aux_distance(flat, side).second;
    std::pair<Zonotope, Zonotope> step = aux_step(loc, flat, U_state, high, method);
    for (double left = aux_distance(step.second, side).second; left >= 0;
         left = aux_distance(step.second, side).second) {
        // each longer step must get closer
        if (left >= last) {
            CORA_FAIL(Error::not_supported,
                      std::string("the guard intersection pancake needs a flow that takes the "
                                  "whole set across the guard; here a part stays before it"));
        }
        last = left;
        low = high;
        high += dt;
        step = aux_step(loc, flat, U_state, high, method);
    }
    Zonotope over = step.first;
    for (int i = 0; i < 10; ++i) {
        const double half = (low + high) / 2;
        step = aux_step(loc, flat, U_state, half, method);
        if (aux_distance(step.second, side).second < 0) {
            over = step.first;
            high = half;
        } else {
            low = half;
        }
    }
    return over;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set priv_guard_intersect_pancake(const Location &loc, const HyperplaneCrossing &K,
                                 const Polytope &guard, const Zonotope &U_state,
                                 const alg::Pancake &method) {
    // 1. the side of the hyperplane that the start set is on, and its largest distance
    const Side side = aux_side(K.start, guard);
    const double largest = aux_distance(K.start, side).second;
    // 2. the set flattened in front of the hyperplane by the slowed flow
    const Zonotope flat = aux_flattened(aux_slowed(loc, side, largest), K, U_state, side, method);
    // 3. the set over the shortest step of the flow that ends beyond the hyperplane
    const Zonotope over = aux_step_across(loc, flat, U_state, K.time_step, side, method);
    // 4. on the hyperplane
    return priv_onto_guard(over, guard);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
