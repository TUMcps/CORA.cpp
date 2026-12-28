// observe - set-based state estimation of a discrete-time nonlinear system
//
// Encloses the state of x(k+1) = f(x(k), u(k)) + w(k), y(k) = g(x(k), u(k)) + v(k), g linear, at
// the K steps of the measured outputs, given x(0) in X0, w(k) in W and v(k) in V [1]. The observers
// are the strip-based ones and the intersection-free FRad-C of a linear system; each step
// linearizes f at the center of the estimate and adds the Lagrange remainder of the tensor order
// (lin), reduced to the zonotope order of the observer. FRad-B reads the state matrix at the center
// of the set it cuts. Raises Error::not_supported for another observer, for a g that is not linear
// and for sets that are no zonotopes (or intervals).
//
// Syntax:
//           R = sys.observe(problem);
//           R = sys.observe(problem, alg);
//           R = sys.observe(problem, alg, lin);
//
// Inputs:
//           sys - a discrete-time nonlinear system with a linear output equation
//           problem - the sets X0, W (n) and V (p), the measured outputs and the input
//           alg - FRadA, FRadB, FRadC, VolMinA or VolMinB with their options; optional, default:
//             FRadA
//           lin - tensor_order and error_order of the remainder; optional, default: 2 and 1
//
// Outputs:
//           R - the estimates as the time-point zonotopes of a reach set
//
// Guarantee: outer
//
// Example:
//           R = sys.observe({.initial_set = X0, .disturbance_set = W, .noise_set = V,
//                            .measurements = y}, alg::VolMinA{});
//
// See also: LinearSysDT::observe, linear_observe.h, reach
//
// References:
//    [1] M. Althoff, J. J. Rath. "Comparison of set-based techniques for guaranteed state
//        estimation of linear disturbed systems", Automatica 130, 2021, 109662.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/observe.m
// CORA: contDynamics/@nonlinearSysDT/executeObserver.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_observe_FRadA.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_observe_FRadB.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_observe_FRadC.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_observe_volMinA.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_observe_volMinB.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_observe_intersectionFreeAdaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_b.h"
#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_c.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_observe.h"
#include "cora/dynamics/linear_sys_dt/algorithms/observe_problem.h"
#include "cora/dynamics/linear_sys_dt/algorithms/vol_min_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/vol_min_b.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/private/priv.h"
#include "dynamics/nonlinear_sys_dt/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using sets::Zonotope;


// The Observer and the System ---------------------------------------------------------------------

/// The zonotope order of the observer; raises for one that a nonlinear system does not have.
int aux_order(const alg::LinearObserve &alg) {
    return std::visit(
        [](const auto &a) -> int {
            using A = std::decay_t<decltype(a)>;
            validate_options(a);
            if constexpr (std::is_same_v<A, alg::FRadA> || std::is_same_v<A, alg::FRadB> ||
                          std::is_same_v<A, alg::FRadC> || std::is_same_v<A, alg::VolMinA> ||
                          std::is_same_v<A, alg::VolMinB>) {
                return a.zonotope_order;
            } else {
                CORA_FAIL(Error::not_supported,
                          std::string("observe of a NonlinearSysDT has frad_a, frad_b, frad_c, "
                                      "vol_min_a and vol_min_b, not ") +
                              A::name);
            }
        },
        alg);
}

/// The system with the output equation of sys and no dynamics: y = C x + D u + k.
LinearSysDT aux_output_system(const NonlinearSysDT &sys, const Tensor &like) {
    const NonlinearSys &g = sys.output_equation();
    const int64_t n = sys.dim(), m = sys.input_dim(), p = sys.output_dim();
    const Tensor x = like.zeros_like({n});
    const std::optional<Tensor> u =
        m > 0 ? std::optional<Tensor>(like.zeros_like({m})) : std::nullopt;
    const Jacobians J = g.jacobian(x, u);
    // D only if the outputs depend on the input, so that the last measurement needs none
    std::optional<Tensor> B, D;
    if (m > 0) {
        B = like.zeros_like({n, m});
        if (J.u.abs().max().item() > 0) {
            D = J.u;
        }
    }
    return LinearSysDT(like.eye_like(n), B, std::nullopt, J.x.reshape(Shape{p, n}), D,
                       g.dynamics(x, u), std::nullopt, std::nullopt, sys.time_step());
}


// The Steps ---------------------------------------------------------------------------------------

/// The input of step k: the constant one, row k (the last one for later steps) or zero.
Tensor aux_input(const std::optional<Tensor> &u, int64_t m, const Tensor &like, std::size_t k) {
    if (!u || m == 0) {
        return like.zeros_like({m});
    }
    if (u->ndim() == 1) {
        return *u;
    }
    const int64_t row = std::min(int64_t(k), u->shape()[0] - 1);
    return u->slice(0, row, row + 1).squeeze(0);
}

/// The prediction and the linearization of the steps, for the observers of the linear system.
void aux_model(ObserveData &d, const NonlinearSysDT &sys, const std::optional<Tensor> &u,
               const alg::DiscreteLinearization &lin) {
    const int64_t m = sys.input_dim();
    d.predict = [&sys, u, lin, m](const Zonotope &R, std::size_t k) {
        const Tensor uk = aux_input(u, m, R.center(), k);
        const std::optional<Zonotope> U =
            m > 0 ? std::optional<Zonotope>(Zonotope(uk, uk.zeros_like({0, m}))) : std::nullopt;
        return priv_lin_reach(sys, R, U, lin).first;
    };
    d.linearize = [&sys, u, lin, m](const Zonotope &R, std::size_t k) {
        const NonlinearSys &f = sys.state_equation();
        const Tensor &p = R.center();
        const Tensor uk = aux_input(u, m, p, k);
        const std::optional<Tensor> uu = m > 0 ? std::optional<Tensor>(uk) : std::nullopt;
        const Tensor A = f.jacobian(p, uu).x;
        const int64_t n = p.shape()[0];
        // x+ = f(p) + A (x - p) + e
        const Tensor drift = f.dynamics(p, uu) - A.matmul(p.reshape(Shape{n, 1})).reshape(Shape{n});
        // the input is known: the centered input set is the point 0
        std::optional<Zonotope> U0;
        if (m > 0) {
            U0 = Zonotope(uk.zeros_like({m}), uk.zeros_like({0, m}));
        }
        const Zonotope e = priv_lin_error(f, R - p, U0, p, uk, lin);
        return ObserveStep{A, drift, e};
    };
}

/// The estimates, intersection-free for FRad-C and else cut by strips, as a reach set.
ReachSet<sets::Set> aux_estimates(const ObserveData &d, const alg::LinearObserve &alg,
                                  const alg::DiscreteLinearization &lin, double dt) {
    ReachSet<sets::Set> R;
    R.time_step = dt;
    R.time_point = std::holds_alternative<alg::FRadC>(alg)
                       ? priv_observe_intersection_free(d, std::nullopt, lin.zonotope_order)
                       : priv_observe_strip(d, alg);
    R.algorithm = std::visit([](const auto &a) { return std::string(a.name); }, alg);
    return R;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<sets::Set> NonlinearSysDT::observe(const ObserveProblem &problem,
                                            const alg::LinearObserve &alg,
                                            const alg::DiscreteLinearization &lin) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_options(lin);
        if (!output_is_linear()) {
            CORA_FAIL(Error::not_supported,
                      std::string("set-based observers only support linear output equations"));
        }
        if (!problem.initial_set) {
            CORA_FAIL(Error::wrong_value, std::string("observe needs the initial set X0"));
        }
    }
    // 1. the observer and its zonotope order, which also reduces the sets of the steps
    alg::DiscreteLinearization steps = lin;
    steps.zonotope_order = aux_order(alg);
    // 2. the measurements without g(0, 0) + D u(k), and the sets, by the output equation
    const Tensor like = problem.initial_set->get().center();
    ObserveData data = priv_observe_data(aux_output_system(*this, like), problem);
    // 3. the linearization of the steps
    aux_model(data, *this, problem.input, steps);
    // 4. the estimates of the observer
    return aux_estimates(data, alg, steps, time_step());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
