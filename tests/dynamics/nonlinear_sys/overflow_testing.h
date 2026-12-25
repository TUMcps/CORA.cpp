// overflow_testing - dynamics whose range over the box of a step overflows, for the tests of both
//
// The system x1' = exp(1e150 x1 + 1e150 x2), x2' = 0 from a box with x1 up to 4e158 and x2 down to
// -4e158: over the box the sum has the upper end Inf - Inf = NaN, so exp ranges over [0, NaN]. Some
// states of the box leave every bound at once, so no algorithm may return a set and no
// specification may be shown, of the system alone, in a closed loop, as a differential-algebraic
// system or as the flow of a hybrid automaton. The enclosures of the field and of its derivatives
// refuse such a range; the bounds of a step keep a NaN.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"
#include "testing.h"

#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace test::overflow {

namespace alg = cora::dynamics::alg;
namespace nn = cora::nn;
using cora::Error, cora::Rng, cora::Tensor;
using cora::dynamics::ClosedLoopOptions, cora::dynamics::NeurNetContrSys;
using cora::dynamics::HybridAutomaton, cora::dynamics::HybridReachProblem;
using cora::dynamics::HybridReachSet, cora::dynamics::Location, cora::dynamics::Region;
using cora::dynamics::NonlinDASys, cora::dynamics::NonlinearSys, cora::dynamics::ReachProblem;
using cora::dynamics::TimedSpecification, cora::dynamics::Verdict;
using cora::sets::CompOp, cora::sets::Interval, cora::sets::LevelSet, cora::sets::Polytope;
using cora::sets::PolyZonotope, cora::sets::Zonotope;
using cora::specification::Specification, cora::specification::Stl;
using cora::specification::StlExpr, cora::specification::StlInterval;
using cora::tensor::Expr, cora::tensor::Range;

using Vars = std::vector<Expr>;

inline constexpr double kStep = 0x1p-6;

/// exp(1e150 x1 + 1e150 x2).
inline Expr overflow(const Vars &x) { return exp(1e150 * x[0] + 1e150 * x[1]); }

/// The system with m inputs that do not act.
inline NonlinearSys witness(int64_t m = 0) {
    return NonlinearSys([](const Vars &x, const Vars &) { return Vars{overflow(x), 0.0 * x[0]}; },
                        2, m);
}

/// x1 in [-1e162, 4e158] and x2 in [-4e158, -3e158]: few of its states have x1 + x2 > 0.
inline Zonotope start() {
    return Zonotope(Tensor({-4.998e161, -3.5e158}), Tensor({{5.002e161, 0.0}, {0.0, 0.5e158}}));
}

/// The specification x1 <= 1e160.
inline Specification bounded() {
    return Specification::safe_set(Polytope(Tensor({{1.0, 0.0}}), Tensor({1e160})));
}

/// Whether the call ends without a set: it raises, or its run is not completed.
inline bool refused(const std::function<bool()> &completes) {
    try {
        return !completes();
    } catch (const Error &) {
        return true;
    }
}


// One system --------------------------------------------------------------------------------------

/// Every step of alg lin, the polynomial step and the two adaptive algorithms.
inline void reach_returns_no_set(const std::string &b) {
    const NonlinearSys sys = witness();
    const ReachProblem<> problem{.initial_set = start(), .t_final = kStep};
    using alg::ErrorBound, alg::LinearStep;
    // every linear step, error bound and tensor order
    for (const LinearStep step :
         {LinearStep::closed_form, LinearStep::coralean, LinearStep::cora}) {
        for (const ErrorBound bound : {ErrorBound::region, ErrorBound::loop}) {
            for (const int order : {2, 3}) {
                alg::Linearization lin{.time_step = kStep, .tensor_order = order};
                lin.linear_step = step;
                lin.error_bound = bound;
                if (order == 3) {
                    lin.error_order = 10;
                    lin.intermediate_order = 10;
                }
                check(refused([&] { return sys.reach(problem, lin).completed; }),
                      b + ": lin, step " + std::to_string(int(step)) + ", bound " +
                          std::to_string(int(bound)) + ", order " + std::to_string(order));
            }
        }
    }
    // the adaptive algorithm, and the two on polynomial zonotopes
    check(refused([&] { return sys.reach(problem, alg::LinearizationAdaptive{}).completed; }),
          b + ": lin-adaptive");
    const ReachProblem<PolyZonotope> poly{.initial_set = PolyZonotope(start()), .t_final = kStep};
    check(refused([&] {
              return sys.reach(poly, alg::Polynomialization{.time_step = kStep}).completed;
          }),
          b + ": poly");
    check(refused([&] { return sys.reach(poly, alg::PolynomializationAdaptive{}).completed; }),
          b + ": poly-adaptive");
}

/// No formula is shown.
inline void verify_shows_nothing(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Stl below = (x[0] < 1e160).globally(StlInterval(0, kStep));
    check(refused([&] {
              return witness().verify({.initial_set = start(), .t_final = kStep}, below,
                                      alg::Linearization{.time_step = kStep});
          }),
          b + ": verify");
}

/// The enclosures refuse the range, whichever end is NaN; those of a box without overflow do not.
inline void enclosures_refuse(const std::string &b) {
    const Interval wide = start().interval();
    const Range box(wide.inf().expand_dims(-1), wide.sup().expand_dims(-1));
    const Range small(test::column({-1e-150, 0.0}), test::column({1e-150, 0.0}));
    const auto refuse = [&](const std::string &name, const std::function<void(const Range &)> &f) {
        check(test::raises([&] { f(box); }, Error::reach_set_explosion), b + ": " + name);
        check(!test::throws([&] { f(small); }), b + ": " + name + " of a small box");
    };
    // the field over the box is [0, NaN], its negative [NaN, 0]
    for (const double sign : {1.0, -1.0}) {
        const std::string of = sign > 0 ? "" : " of -f";
        const NonlinearSys sys(
            [sign](const Vars &x, const Vars &) { return Vars{sign * overflow(x), 0.0 * x[0]}; }, 2,
            0);
        refuse("enclosure" + of, [&](const Range &r) { (void)sys.enclosure(r); });
        refuse("the field of a step" + of, [&](const Range &r) {
            (void)cora::dynamics::priv_field_enclosure(sys, r, std::nullopt);
        });
        refuse("hessian_enclosure" + of, [&](const Range &r) { (void)sys.hessian_enclosure(r); });
        refuse("the Hessian of a step" + of, [&](const Range &r) {
            (void)cora::dynamics::priv_hessian_enclosure(sys, r, std::nullopt);
        });
    }
    // only the entries of the second component overflow
    const NonlinearSys later(
        [](const Vars &x, const Vars &) { return Vars{pow(x[0], 2), overflow(x)}; }, 2, 0);
    refuse("a later entry of hessian_enclosure",
           [&](const Range &r) { (void)later.hessian_enclosure(r); });
    // the same flow with a constraint
    const NonlinDASys dae(
        [](const Vars &x, const Vars &, const Vars &) { return Vars{overflow(x), 0.0 * x[0]}; },
        [](const Vars &x, const Vars &y, const Vars &) { return Vars{y[0] - x[0]}; }, 2, 0, 1);
    const Range y(test::column({0.0})), none(Tensor::zeros({0, 1}));
    refuse("hessian_enclosure with a constraint",
           [&](const Range &r) { (void)dae.hessian_enclosure(r, y, none); });
    // the third derivative 1e270 exp(1e90 x) is finite at 1e-89, not at 5e-88
    const NonlinearSys steep([](const Vars &x, const Vars &) { return Vars{exp(1e90 * x[0])}; }, 1,
                             0);
    check(!test::throws([&] { (void)steep.third_order_enclosure(Range(test::column({1e-89}))); }),
          b + ": finite third derivatives");
    check(test::raises([&] { (void)steep.third_order_enclosure(Range(test::column({5e-88}))); },
                       Error::reach_set_explosion),
          b + ": infinite third derivatives");
    // the same at a point: the Jacobian 1e90 exp(1e90 x) overflows, and f does not
    check(test::raises(
              [&] {
                  (void)cora::dynamics::priv_jacobians(steep, Tensor::from_data({6e-88}, {1}),
                                                       std::nullopt);
              },
              Error::reach_set_explosion),
          b + ": an infinite Jacobian");
}

/// The bounds of a step keep a NaN of either end, where std::max may drop it.
inline void bounds_keep_a_nan(const std::string &b) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const cora::dynamics::Box &r :
         {cora::dynamics::Box{{0.0}, {nan}}, cora::dynamics::Box{{nan}, {0.0}}}) {
        const std::string end = std::isnan(r.lo[0]) ? "lower" : "upper";
        check(std::isnan(cora::dynamics::priv_norm_mag(r)[0]),
              b + ": the magnitude keeps the NaN of the " + end + " end");
        const cora::dynamics::Box hull = cora::dynamics::priv_hull(r, {1.0});
        check(std::isnan(hull.lo[0]) || std::isnan(hull.hi[0]), b + ": the hull keeps it, " + end);
        const cora::dynamics::Box error = cora::dynamics::priv_hessian_remainder(
            {r.lo, r.hi}, {}, cora::dynamics::Box{{-1.0}, {1.0}}, std::nullopt, {0.0}, {}, 1, {});
        check(std::isnan(error.hi[0]), b + ": the remainder keeps it, " + end);
    }
}


// The systems with a nonlinear plant --------------------------------------------------------------

/// The closed loop with a network that does nothing: no set, no verdict.
inline void closed_loop_is_not_verified(const std::string &b) {
    const nn::NeuralNetwork idle({{Tensor({{0.0, 0.0}}), Tensor({0.0})}});
    const NeurNetContrSys sys(witness(1), idle, kStep);
    ClosedLoopOptions options;
    options.plant = {.time_step = kStep, .taylor_terms = 4, .zonotope_order = 20};
    const TimedSpecification spec{bounded()};
    Rng rng(1);
    check(refused([&] {
              return sys.verify(start(), std::nullopt, kStep, options, spec, 1, rng).verdict ==
                     Verdict::verified;
          }),
          b + ": closed loop, verify");
    check(refused([&] { return sys.reach(start(), std::nullopt, kStep, options).completed; }),
          b + ": closed loop, reach");
}

/// The same flow with the constraint y = x1.
inline void dae_returns_no_set(const std::string &b) {
    const NonlinDASys sys(
        [](const Vars &x, const Vars &, const Vars &) { return Vars{overflow(x), 0.0 * x[0]}; },
        [](const Vars &x, const Vars &y, const Vars &) { return Vars{y[0] - x[0]}; }, 2, 0, 1);
    check(refused([&] {
              return sys
                  .reach({.initial_set = start(),
                          .t_final = kStep,
                          .y0_guess = test::vec({-4.998e161})},
                         alg::DaeLinearization{.time_step = kStep})
                  .completed;
          }),
          b + ": differential-algebraic");
}

/// A hybrid automaton of one location with the region x1 <= 1e163, a polytope or a level set, from
/// a zonotope or a polynomial zonotope: not verified, neither by the proven reach.
inline void hybrid_is_not_verified(const std::string &b) {
    const Expr off = Expr::var(0) - 1e163, bad = Expr::var(0) - 1e160;
    const Region polytope(Polytope(Tensor({{1.0, 0.0}}), Tensor({1e163})));
    const Specification spec = Specification::safe_set(LevelSet(bad, 2, CompOp::le));
    const alg::FlowAlgorithm lin(alg::Linearization{.taylor_terms = 3, .zonotope_order = 20});
    const alg::FlowAlgorithm poly(alg::Polynomialization{.taylor_terms = 3, .zonotope_order = 10});
    // the proven reach takes a level set region or a polynomial start set
    const HybridReachProblem from_zonotope{.initial_set = start(), .t_final = kStep};
    const HybridReachProblem from_poly{.initial_poly_set = PolyZonotope(start()), .t_final = kStep};
    const auto refuse = [&](const std::string &name, const Region &region,
                            const HybridReachProblem &problem, const alg::FlowAlgorithm &flow) {
        const HybridAutomaton HA("overflow", {Location("only", region, {}, witness())});
        const alg::HybridStandard a{.time_step = {kStep}, .flow = {flow}};
        check(refused([&] {
                  const HybridReachSet R = HA.reach(problem, a, {{spec}});
                  return R.verified;
              }),
              b + ": hybrid automaton, " + name);
    };
    refuse("polytope", polytope, from_zonotope, lin);
    refuse("level set", Region(LevelSet(off, 2, CompOp::le)), from_zonotope, lin);
    refuse("polytope, polynomial start", polytope, from_poly, lin);
    refuse("polynomial step", polytope, from_poly, poly);
}

/// All of them on the current backend, whose name the messages carry.
inline void all_are_refused(const std::string &b) {
    reach_returns_no_set(b);
    verify_shows_nothing(b);
    enclosures_refuse(b);
    bounds_keep_a_nan(b);
    closed_loop_is_not_verified(b);
    dae_returns_no_set(b);
    hybrid_is_not_verified(b);
}

} // namespace test::overflow

// ---------------------------------------  END OF CODE  ---------------------------------------- //
