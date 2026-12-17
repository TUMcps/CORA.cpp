// priv_observe_czn - the constrained-zonotope observers of a discrete-time linear system
//
// Each step predicts the constrained zonotope, A R + B u + c + E W, and cuts it with the
// measurement, then reduces it (Girard); the first estimate is X0 cut by y(0) [1]. CZN-A cuts
// exactly: the points x of R with C x in y - V (con_intersect). CZN-B cuts with the strips |C x -
// y| <= sigma of the box of V by the gain Lambda = Rb C' (C Rb C' + F F')^-1, Rb = A P A' + E E',
// where P = G' G of the generators of R and E, F those of W and V (a gain of the prediction, not
// the optimal one; every gain encloses the intersection). Raises Error::not_supported if X0 is
// no zonotope or constrained zonotope, or W or V is no zonotope.
//
// Syntax:
//           std::vector<sets::Set> R = priv_observe_czn(d, exact, zonotope_order);
//
// Inputs:
//           d - the data of the problem (priv_observe_data)
//           exact - true for CZN-A, false for CZN-B
//           zonotope_order - the estimates are reduced to zonotope_order * n generators
//
// Outputs:
//           R - the constrained zonotopes that enclose x(0), ..., x(K-1)
//
// See also: observe, con_zonotope.h (con_intersect, intersect_strip)
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: A new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_CZN_A.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_CZN_B.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using sets::ConZonotope;
using sets::Zonotope;

/// The cut of CZN-A and CZN-B, with what both read.
struct Cutter {
    const ObserveData &d;
    bool exact;
    Zonotope V;
    Tensor Qw, Qv, sigma;

    /// R cut by the measurement y.
    ConZonotope operator()(const ConZonotope &R, const Tensor &y) const {
        const int64_t p = d.C.shape()[0];
        // CZN-A: the points whose output lies in y - V
        if (exact) {
            const Zonotope Y = V.linear_map(d.C.eye_like(p) * -1.0).plus(y);
            return R.con_intersect(ConZonotope(Y), d.C);
        }
        // CZN-B: the strips of the box of V by the gain of the generators of R
        const Tensor &G = R.generators();
        const Tensor Rb =
            d.A.matmul(G.matrix_transpose().matmul(G)).matmul(d.A.matrix_transpose()) + Qw;
        const Tensor RC = Rb.matmul(d.C.matrix_transpose());
        const Tensor S = d.C.matmul(RC) + Qv;
        const Tensor Lambda = S.solve(RC.matrix_transpose()).matrix_transpose();
        return R.intersect_strip(d.C, sigma, y - V.center(), Lambda);
    }
};

/// The initial set as a constrained zonotope.
ConZonotope aux_initial(const sets::Set &X0) {
    if (X0.is<ConZonotope>()) {
        return X0.as<ConZonotope>();
    }
    if (X0.is<Zonotope>()) {
        return ConZonotope(X0.as<Zonotope>());
    }
    CORA_FAIL(Error::not_supported,
              "CZN-A and CZN-B need a zonotope or constrained zonotope X0, got a " +
                  X0.class_name());
}

/// The cut of the observer, with E E', F F' and the radius of the box of V for CZN-B.
Cutter aux_cutter(const ObserveData &d, bool exact, const Zonotope &W) {
    const Zonotope V = priv_observe_zonotope(d.V, d.A, d.C.shape()[0], "V");
    return {d,
            exact,
            V,
            W.generators().matrix_transpose().matmul(W.generators()),
            V.generators().matrix_transpose().matmul(V.generators()),
            V.generators().abs().sum(0)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<sets::Set> priv_observe_czn(const ObserveData &d, bool exact, int zonotope_order) {
    // 1. the disturbance, and the cut of the observer
    const Zonotope W = priv_observe_zonotope(d.W, d.A, d.A.shape()[0], "W");
    const Cutter cut = aux_cutter(d, exact, W);
    // 2. the first estimate: X0 cut by y(0)
    ConZonotope R = cut(aux_initial(d.X0), d.y[0]);
    std::vector<sets::Set> out{sets::Set(R)};
    // 3. each step: the prediction, cut by the next measurement, reduced
    for (std::size_t k = 0; k + 1 < d.y.size(); ++k) {
        R = cut(R.linear_map(d.A).plus(d.drift[k]).plus(W), d.y[k + 1]).reduce(zonotope_order);
        out.emplace_back(R);
    }
    // 4. the estimates, one per measurement
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
