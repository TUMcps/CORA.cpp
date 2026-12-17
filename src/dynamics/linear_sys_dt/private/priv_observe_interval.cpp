// priv_observe_interval - the interval observer of a discrete-time linear system
//
// The estimate of the Luenberger observer, x^(k+1) = A x^(k) + B u(k) + c + L (y(k) - C x^(k))
// from the center of X0, plus the box of each part of its error [1]. With M = A - L C the error
// is e(k) = M^k (x(0) - x^(0)) + sum_j M^(k-1-j) (E w(j) - L v(j)), so the estimate x^(k) + box(M^k
// (X0 - x^(0))) + sum_{i<k} box(M^i (E W - L V)) encloses x(k) for any gain L. The first estimate
// is the box of X0. This is Hinf-G with its gain.
//
// Syntax:
//           std::vector<sets::Set> R = priv_observe_interval(d, L);
//
// Inputs:
//           d - the data of the problem (priv_observe_data)
//           L - the observer gain (n, p)
//
// Outputs:
//           R - the intervals that enclose x(0), ..., x(K-1)
//
// See also: observe, priv_observe_intersection_free
//
// References:
//    [1] M. Althoff, J. J. Rath. "Comparison of set-based techniques for guaranteed state
//        estimation of linear disturbed systems", Automatica 130, 2021, 109662.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_interval.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_HinfG.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The radius of the box of a zonotope: the sum of the absolute generators.
Tensor aux_radius(const sets::Zonotope &Z) { return Z.generators().abs().sum(0); }

/// The observer and its error: the estimate x of the Luenberger observer, the error E0 of X0
/// mapped by M^k, the error D of the next step (M^k (E W - L V)) and the sum of the boxes of the
/// errors of the steps so far (center, radius).
struct State {
    Tensor x;
    sets::Zonotope E0, D;
    Tensor center, radius;
};

/// The state at the first measurement: x the center of X0, E0 = X0 - x, D = E W - L V.
State aux_start(const ObserveData &d, const Tensor &L) {
    const int64_t n = d.A.shape()[0], p = d.C.shape()[0];
    const sets::Zonotope X0 = priv_observe_zonotope(d.X0, d.A, n, "X0");
    const sets::Zonotope W = priv_observe_zonotope(d.W, d.A, n, "W");
    const sets::Zonotope V = priv_observe_zonotope(d.V, d.A, p, "V");
    return {X0.center(), sets::Zonotope(X0.center().zeros_like(), X0.generators()),
            W.plus(V.linear_map(L * -1.0)), X0.center().zeros_like(), X0.center().zeros_like()};
}

/// The state one step later, with the measurement y(k) and M = A - L C.
void aux_advance(const ObserveData &d, const Tensor &L, const Tensor &M, State &s, std::size_t k) {
    const int64_t n = d.A.shape()[0], p = d.C.shape()[0];
    const Tensor innovation = d.y[k] - d.C.matmul(s.x.reshape(Shape{n, 1})).reshape(Shape{p});
    s.x = d.A.matmul(s.x.reshape(Shape{n, 1})).reshape(Shape{n}) + d.drift[k] +
          L.matmul(innovation.reshape(Shape{p, 1})).reshape(Shape{n});
    s.E0 = s.E0.linear_map(M);
    s.center = s.center + s.D.center();
    s.radius = s.radius + aux_radius(s.D);
    s.D = s.D.linear_map(M);
}

/// The estimate of the state: x plus the boxes of the errors.
sets::Interval aux_estimate(const State &s) {
    const Tensor r = s.radius + aux_radius(s.E0);
    return {s.x + s.center - r, s.x + s.center + r};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<sets::Set> priv_observe_interval(const ObserveData &d, const Tensor &L) {
    // 1. the error matrix, and the observer from the center of X0 with its errors
    const Tensor M = d.A - L.matmul(d.C);
    State s = aux_start(d, L);
    // 2. the first estimate: the box of X0
    std::vector<sets::Set> out{sets::Set(aux_estimate(s))};
    // 3. each step: the observer and its errors, and the estimate
    for (std::size_t k = 0; k + 1 < d.y.size(); ++k) {
        aux_advance(d, L, M, s, k);
        out.emplace_back(aux_estimate(s));
    }
    // 4. the estimates, one per measurement
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
