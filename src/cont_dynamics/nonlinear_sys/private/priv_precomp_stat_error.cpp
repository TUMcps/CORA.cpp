// priv_precomp_stat_error - the static part of the error of a step with alg "poly"
//
// The Hessians H of the components at (x*, u*) map the set Z = (Rdelta reduced to error_order, 0)
// by z_i = 1/2 x' H_i x; as a polynomial zonotope the image keeps the dependency of its
// generators on the factors of the initial set. The result is reduced to intermediate_order.
// Zdelta is the zonotope of Rdelta, reduced to error_order, with the input 0. It is computed
// once per step, as the error of the step changes while the loop of priv_poly_reach runs.
//
// Syntax:
//           PolyStaticError s = priv_precomp_stat_error(sys, Rdelta, lin, has_inputs, alg);
//
// Inputs:
//           sys - the system
//           Rdelta - the set relative to lin.x_star
//           lin - the linearization
//           has_inputs - whether the system has inputs
//           alg - error_order and intermediate_order
//
// Outputs:
//           s - the Hessians, Zdelta and the static error
//
// See also: priv_abstrerr_poly, priv_poly_reach

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@contDynamics/private/priv_precompStatError.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys/private/priv.h"
#include "cora/cont_dynamics/algorithms/polynomialization.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

PolyStaticError priv_precomp_stat_error(const NonlinearSys &sys, const PolyZonotope &Rdelta,
                                        const Linearized &lin, bool has_inputs,
                                        const alg::Polynomialization &alg) {
    // 1. the sizes
    const int64_t n = sys.dim(), m = sys.input_dim();
    // 2. the reduced sets, with the static input 0 as a point set of dimension m
    const PolyZonotope Rred = Rdelta.reduce(alg.error_order);
    const Zonotope Rdelta_z = Rdelta.zonotope().reduce(alg.error_order);
    const Zonotope Ustat = Zonotope(lin.x_star.zeros_like({m}), lin.x_star.zeros_like({0, m}));
    // 3. with the input
    const PolyZonotope Z = has_inputs ? Rred.cart_prod(Ustat) : Rred;
    const Zonotope Zdelta = has_inputs ? Rdelta_z.cart_prod(Ustat) : Rdelta_z;
    // 4. the Hessians at the expansion point
    const std::vector<Tensor> H =
        sys.hessian(lin.x_star, has_inputs ? std::optional<Tensor>(lin.u_star) : std::nullopt);
    // 5. 1/2 quadMap(Z, H)
    const PolyZonotope second = Z.quad_map(H).linear_map(lin.x_star.eye_like(n) * 0.5);
    // 6. the Hessians, Zdelta and the static error, reduced
    return {H, Zdelta, second.reduce(alg.intermediate_order)};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
