// observe - set-based state estimation of a discrete-time linear system
//
// Encloses the state x(k) of x(k+1) = A x(k) + B u(k) + c + E w(k), y(k) = C x(k) + D u(k) + k +
// F v(k) at the K steps of the measured outputs y(0), ..., y(K-1), given x(0) in X0, w(k) in W and
// v(k) in V [1]. The observer (linear_observe.h) chooses the set and how a measurement cuts it. The
// known parts are moved out of the measurements (y - D u - k) and into the prediction (B u + c);
// W is mapped by E and V by F (the identity without them), so the sets are those of the
// disturbance and the noise. Raises Error::wrong_value if the problem lacks X0 or the
// measurements, or an ellipsoidal observer lacks W or V; Error::solver_issue if no gain makes the
// error of an observer without a given one contract;
// Error::dimension_mismatch if a set, the measurements, the input or a gain do not fit the system;
// Error::not_supported if a set is not of the class of the observer.
//
// Syntax:
//           R = sys.observe(problem);
//           R = sys.observe(problem, alg);
//           R = sys.observe(problem, custom);
//           R = sys.observe(problem, name);
//           R = sys.observe(problem, name, options);
//
// Inputs:
//           sys - a linear discrete-time system
//           problem - the sets X0, W and V, the measured outputs and the input (observe_problem.h)
//           alg - an observer of linear_observe.h with its options; optional, default: alg::FRadA{}
//           custom - an observer of one's own, a struct with name, fields() and run
//           name - the name of an observer (cora::choices("LinearSysDT.observe", "alg"))
//           options - its options by name; optional, default: none
//
// Outputs:
//           R - the estimates as the time-point sets of a reach set: R.time_point[k] encloses x(k)
//             (zonotopes, constrained zonotopes, intervals or ellipsoids, by the observer)
//
// Example:
//           R = sys.observe({.initial_set = X0, .disturbance_set = W, .noise_set = V,
//                            .measurements = y}, alg::FRadB{});
//
// See also: linear_observe.h, reach, simulate
//
// References:
//    [1] M. Althoff, J. J. Rath. "Comparison of set-based techniques for guaranteed state
//        estimation of linear disturbed systems", Automatica 130, 2021, 109662.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/executeObserver.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/czn_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/czn_b.h"
#include "cora/dynamics/linear_sys_dt/algorithms/eso_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/eso_b.h"
#include "cora/dynamics/linear_sys_dt/algorithms/eso_c.h"
#include "cora/dynamics/linear_sys_dt/algorithms/eso_d.h"
#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_c.h"
#include "cora/dynamics/linear_sys_dt/algorithms/hinf_g.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_observe.h"
#include "cora/dynamics/linear_sys_dt/algorithms/nom_g.h"
#include "cora/dynamics/linear_sys_dt/algorithms/observe_problem.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_b.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_c.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_d.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_e.h"
#include "cora/dynamics/linear_sys_dt/algorithms/rauch_tung_striebel.h"
#include "cora/dynamics/linear_sys_dt/algorithms/ropo.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// The gain of an observer that takes one, else none.
template <class A>
std::optional<Tensor> aux_gain_of(const A &a) {
    if constexpr (requires { a.gain; }) {
        return a.gain;
    } else {
        return std::nullopt;
    }
}

/// Raises if a given gain has not the shape (n, p).
void aux_check_gain(const std::optional<Tensor> &gain, const char *type, int64_t n, int64_t p) {
    if (!gain) {
        return; // it is computed
    }
    if (gain->ndim() != 2 || gain->shape()[0] != n || gain->shape()[1] != p) {
        CORA_FAIL(Error::dimension_mismatch, "the gain of " + std::string(type) + " must be (" +
                                                 std::to_string(n) + ", " + std::to_string(p) +
                                                 ")");
    }
}

/// Raises if the observer is refused: its options, and its gain.
void aux_check_inputs(const LinearSysDT &sys, const alg::LinearObserve &alg) {
    std::visit(
        [&](const auto &a) {
            using A = std::decay_t<decltype(a)>;
            validate_options(a);
            if constexpr (requires { a.gain; }) {
                aux_check_gain(aux_gain_of(a), A::type, sys.dim(), sys.output_dim());
            }
        },
        alg);
}


// The observers -----------------------------------------------------------------------------------

/// The gain of an observer that was given none.
template <class A>
Tensor aux_gain(const ObserveData &d) {
    if constexpr (std::is_same_v<A, alg::PRadA>) {
        return priv_observe_gain_p_rad_a(d);
    } else if constexpr (std::is_same_v<A, alg::NomG>) {
        return priv_observe_gain_nom_g(d);
    } else if constexpr (std::is_same_v<A, alg::HinfG>) {
        return priv_observe_gain_h_inf_g(d);
    } else {
        return priv_observe_gain_p_rad(d, std::is_same_v<A, alg::PRadB>   ? PRadRule::b
                                          : std::is_same_v<A, alg::PRadC> ? PRadRule::c
                                          : std::is_same_v<A, alg::PRadD> ? PRadRule::d
                                                                          : PRadRule::e);
    }
}

/// The observer with its gain: a missing one is computed (ESO-C and ESO-D do so themselves, with
/// their certificate).
alg::LinearObserve aux_with_gain(const ObserveData &d, const alg::LinearObserve &alg) {
    return std::visit(
        [&](auto a) -> alg::LinearObserve {
            using A = std::decay_t<decltype(a)>;
            constexpr bool eso = std::is_same_v<A, alg::EsoC> || std::is_same_v<A, alg::EsoD>;
            if constexpr (requires { a.gain; } && !eso) {
                if (!a.gain) {
                    a.gain = aux_gain<A>(d);
                }
            }
            return a;
        },
        alg);
}

/// The estimates of the observer.
std::vector<sets::Set> aux_estimates(const ObserveData &d, const alg::LinearObserve &alg) {
    return std::visit(
        [&](const auto &a) -> std::vector<sets::Set> {
            // one function per family of observers
            using A = std::decay_t<decltype(a)>;
            if constexpr (std::is_same_v<A, alg::Ropo>) {
                return priv_observe_ropo(d, a.reduction_technique);
            } else if constexpr (std::is_same_v<A, alg::RauchTungStriebel>) {
                return priv_observe_rauch_tung_striebel(d);
            } else if constexpr (std::is_same_v<A, alg::FRadC>) {
                return priv_observe_intersection_free(d, std::nullopt, a.zonotope_order);
            } else if constexpr (std::is_same_v<A, alg::PRadE> || std::is_same_v<A, alg::NomG>) {
                return priv_observe_intersection_free(d, a.gain, a.zonotope_order);
            } else if constexpr (std::is_same_v<A, alg::HinfG>) {
                return priv_observe_interval(d, *a.gain);
            } else if constexpr (std::is_same_v<A, alg::CznA> || std::is_same_v<A, alg::CznB>) {
                return priv_observe_czn(d, std::is_same_v<A, alg::CznA>, a.zonotope_order);
            } else if constexpr (std::is_same_v<A, alg::EsoA> || std::is_same_v<A, alg::EsoB>) {
                return priv_observe_eso(d, std::is_same_v<A, alg::EsoB>);
            } else if constexpr (std::is_same_v<A, alg::EsoC> || std::is_same_v<A, alg::EsoD>) {
                return priv_observe_eso_interval(d, std::is_same_v<A, alg::EsoD>, a.gain);
            } else {
                return priv_observe_strip(d, alg);
            }
        },
        alg);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<sets::Set> LinearSysDT::observe(const ObserveProblem &problem,
                                         const alg::LinearObserve &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, alg);
    }
    // 1. the measurements, the known parts of each step and the sets in state and output space
    const ObserveData data = priv_observe_data(*this, problem);
    // 2. the estimates of the observer with its gain, one per measurement
    ReachSet<sets::Set> R;
    R.time_step = time_step();
    R.time_point = aux_estimates(data, aux_with_gain(data, alg));
    // 3. the name of the observer
    R.algorithm = std::visit([](const auto &a) { return std::string(a.name); }, alg);
    return R;
}


// An observer of one's own ------------------------------------------------------------------------

ReachSet<sets::Set> LinearSysDT::observe(
    const ObserveProblem &problem,
    const alg::Algorithm<ReachSet<sets::Set>(const LinearSysDT &, const ObserveProblem &)> &alg)
    const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_options(alg);
    }
    // 1. the estimates, computed by the observer of the user
    return alg.run(*this, problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
