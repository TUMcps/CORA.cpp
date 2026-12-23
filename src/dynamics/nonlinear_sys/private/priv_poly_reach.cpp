// priv_poly_reach - one step of a nonlinear system by polynomialization
//
// As priv_lin_reach, but the set is a polynomial zonotope and the static linearization error (the
// Hessian at the expansion point over the set) stays a polynomial in the factors of the start set.
// The step is one pass of the adaptive algorithm (priv_lin_reach_poly_adaptive_pass) at the fixed
// step size: the dynamic error is guessed as 1.1 times the true error of the step before and
// enlarged until it holds, and both sets are reduced to zonotope_order. It holds every run at
// nearest rounding up to the rounding errors, as the reductions of the pass do (CORALean's
// linReachPolyAdaptivePassFloat, bit for bit at nearest).
//
// Syntax:
//           PolyNonlinearStep s = priv_poly_reach(sys, R, error, U, alg);
//
// Inputs:
//           sys - the system
//           R - the set at the start
//           error - the true error of the step before (n, 1)
//           U - the input set (uncentered, optional)
//           alg - the options of "poly"
//
// Outputs:
//           s - the sets over the step and at its end, and the true error of this step
//
// See also: priv_lin_reach, priv_lin_reach_poly_adaptive_pass
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008.
//    [2] M. Althoff. "Reachability analysis of nonlinear systems using conservative
//        polynomialization and non-convex sets", HSCC 2013.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/linReach.m
// CORA: contDynamics/@contDynamics/private/priv_abstrerr_poly.m
// CORA: contDynamics/@contDynamics/private/priv_precompStatError.m
// CORALean: ContDynamics/NonlinearSys/Operations/LinReachPolyAdaptivePassFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization_adaptive.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_poly_adaptive.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// One pass of the adaptive algorithm at the step size, its reductions at red_factor, the error
/// guessed as 1.1 times that of the step before. Raises if the error loop finds no enclosure.
PolyAdaptivePass aux_pass(const NonlinearSys &sys, const PolyZonotope &R, const Tensor &error,
                          const std::optional<Zonotope> &U, const alg::Polynomialization &alg) {
    Vec guess = error.data();
    for (double &e : guess) {
        e = 1.1 * e;
    }
    alg::PolynomializationAdaptive pass;
    pass.zeta_z = alg.red_factor;
    pass.taylor_terms = alg.taylor_terms;
    pass.fuel = alg.fuel;
    std::optional<PolyAdaptivePass> out =
        priv_lin_reach_poly_adaptive_pass(sys, U, pass, alg.time_step, R, guess);
    if (!out) {
        CORA_FAIL(Error::reach_set_explosion,
                  "the error loop of the polynomialization found no enclosure; shorten the time "
                  "step");
    }
    return std::move(*out);
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyNonlinearStep priv_poly_reach(const NonlinearSys &sys, const PolyZonotope &R,
                                  const Tensor &error, const std::optional<Zonotope> &U,
                                  const alg::Polynomialization &alg) {
    // 1. the input set
    std::optional<Zonotope> V = U;
    // 2. the input 0 without an input set
    if (const int64_t m = sys.input_dim(); m > 0 && !V) {
        V = Zonotope(R.center().zeros_like({m}), R.center().zeros_like({0, m}));
    }
    // 3. one pass at the step size
    const PolyAdaptivePass out = aux_pass(sys, R, error, V, alg);
    // 4. the zero independent generators of the point x*, which the sums of the pass drop
    const auto n = static_cast<int64_t>(out.true_error.size());
    const Zonotope zeros(R.center().zeros_like({n}), R.center().zeros_like({n, n}));
    // 5. both sets reduced to the order (the zeros count towards it), with the true error
    return {priv_poly_reduce_cora(priv_poly_plus(out.Rti, zeros), alg.zonotope_order),
            priv_poly_reduce_cora(priv_poly_plus(out.Rtp, zeros), alg.zonotope_order),
            Tensor::like(error, out.true_error, {n, 1})};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
