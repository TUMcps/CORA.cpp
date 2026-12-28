// priv_observe_intersection_free - the observers without intersection of a discrete-time system
//
// The Luenberger recursion of the zonotope, R(k+1) = (A - L C) R(k) + B u(k) + c + L y(k) - L V
// + E W, reduced (Girard) after every step, from R(0) = X0 [1]. Since x(k+1) = (A - L C) x(k) + B
// u(k) + c + L (y(k) - v(k)) + E w(k), every estimate encloses the state for any gain L. With a
// given gain this is PRad-E and Nom-G; without one, FRad-C: the gain L = A P C' (C P C' + F F')^-1
// of the generators G of R(k), P = G' G, and F those of V, which makes the Frobenius radius of
// the next estimate small. Raises Error::not_supported if X0, W or V are not zonotopes.
//
// Syntax:
//           std::vector<sets::Set> R = priv_observe_intersection_free(d, gain, zonotope_order);
//
// Inputs:
//           d - the data of the problem (priv_observe_data)
//           gain - the observer gain L (n, p); none: the adaptive gain of FRad-C
//           zonotope_order - the estimates are reduced to zonotope_order * n generators
//
// Outputs:
//           R - the zonotopes that enclose x(0), ..., x(K-1)
//
// See also: observe, priv_observe_interval
//
// References:
//    [1] M. Althoff, J. J. Rath. "Comparison of set-based techniques for guaranteed state
//        estimation of linear disturbed systems", Automatica 130, 2021, 109662.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_intersectionFree.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_intersectionFreeAdaptive.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_FRadC.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_PRadE.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_NomG.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using sets::Zonotope;

/// The gain of FRad-C: A P C' (C P C' + F F')^-1 with P = G' G of the estimate.
Tensor aux_adaptive_gain(const ObserveData &d, const Tensor &A, const Zonotope &R,
                         const Tensor &FF) {
    const Tensor &G = R.generators();
    const Tensor P = G.matrix_transpose().matmul(G);
    const Tensor PC = P.matmul(d.C.matrix_transpose());
    const Tensor S = d.C.matmul(PC) + FF;
    // L S = A P C', with S symmetric: L' = S^-1 (A P C')'
    return S.solve(A.matmul(PC).matrix_transpose()).matrix_transpose();
}

/// The zonotopes of the sets, and F F' of the noise for the adaptive gain.
struct Sets {
    Zonotope X0, W, V;
    Tensor FF;
};

/// The sets of the observer.
Sets aux_sets(const ObserveData &d) {
    const int64_t n = d.A.shape()[0], p = d.C.shape()[0];
    const Zonotope V = priv_observe_zonotope(d.V, d.A, p, "V");
    return {priv_observe_zonotope(d.X0, d.A, n, "X0"), priv_observe_zonotope(d.W, d.A, n, "W"), V,
            V.generators().matrix_transpose().matmul(V.generators())};
}

/// One step of the recursion: (A - L C) R + drift + L y(k) - L V + E W (+ the error).
Zonotope aux_step(const ObserveData &d, const Sets &s, const Zonotope &R, const Tensor &L,
                  const ObserveStep &step, std::size_t k) {
    const int64_t n = d.A.shape()[0], p = d.C.shape()[0];
    const Tensor Ly = L.matmul(d.y[k].reshape(Shape{p, 1})).reshape(Shape{n});
    const Zonotope next = R.linear_map(step.A - L.matmul(d.C))
                              .plus(step.drift + Ly)
                              .plus(s.V.linear_map(L * -1.0))
                              .plus(s.W);
    return step.error ? next.plus(*step.error) : next;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<sets::Set> priv_observe_intersection_free(const ObserveData &d,
                                                      const std::optional<Tensor> &gain,
                                                      int zonotope_order) {
    // 1. the zonotopes, and F F' of the noise for the adaptive gain; the first estimate is X0
    const Sets s = aux_sets(d);
    Zonotope R = s.X0;
    std::vector<sets::Set> out{sets::Set(R)};
    // 2. each step: the linearization, the gain, then the recursion, reduced
    for (std::size_t k = 0; k + 1 < d.y.size(); ++k) {
        const ObserveStep step = d.linearize ? d.linearize(R, k) : ObserveStep{d.A, d.drift[k]};
        const Tensor L = gain ? *gain : aux_adaptive_gain(d, step.A, R, s.FF);
        R = aux_step(d, s, R, L, step, k).reduce(zonotope_order);
        out.emplace_back(R);
    }
    // 3. the estimates, one per measurement
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
