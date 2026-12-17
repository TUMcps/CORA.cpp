// priv_observe_eso - the ellipsoidal observers of a discrete-time linear system
//
// Each step predicts the ellipsoid, A R + B u + c + E W, as the outer sum of trace-optimal weight
// p = sqrt(tr Q_W) / (sqrt(tr A Q A') + sqrt(tr Q_W)): shape A Q A' / (1 - p) + Q_W / p [2, eq.
// (21), (48)], then cuts it with the measurement: ESO-A by the strip |C x - y|_2 <= phi of
// Gollamudi et al. [1], phi the largest semi-axis of V, ESO-B by the noise ellipsoid of Liu et al.
// [2] (V and bar_V the transposed Cholesky factor of V^-1), y less the center of V. The first
// estimate is X0 cut by y(0). The ellipsoids are the sets themselves: intersect_strip returns the
// corrected shape (docs/cora-differences.md), so each update starts from the level 1. Raises
// Error::wrong_value without W or V and Error::not_supported if X0, W or V is no ellipsoid.
//
// Syntax:
//           std::vector<sets::Set> R = priv_observe_eso(d, liu);
//
// Inputs:
//           d - the data of the problem (priv_observe_data)
//           liu - false for ESO-A (Gollamudi), true for ESO-B (Liu)
//
// Outputs:
//           R - the ellipsoids that enclose x(0), ..., x(K-1)
//
// See also: observe, ellipsoid.h (intersect_strip)
//
// References:
//    [1] S. Gollamudi, S. Nagaraj, S. Kapoor, Y.-F. Huang. "Set-membership state estimation with
//        optimal bounding ellipsoids", ISITA 1996, pp. 262-265.
//    [2] Y. Liu, Y. Zhao, F. Wu. "Ellipsoidal state-bounding-based set-membership estimation for
//        linear system with unknown-but-bounded disturbances", IET CTA 10(4), 2016, pp. 431-442.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_ESO_A.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_ESO_B.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/set.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using sets::Ellipsoid;

/// The ellipsoid of a set of the data.
Ellipsoid aux_ellipsoid(const std::optional<sets::Set> &S, const char *what) {
    if (!S) {
        CORA_FAIL(Error::wrong_value,
                  std::string("ESO-A and ESO-B need the ellipsoid ") + what + " of the problem");
    }
    if (!S->is<Ellipsoid>()) {
        CORA_FAIL(Error::not_supported, std::string("ESO-A and ESO-B need an ellipsoid ") + what +
                                            ", got a " + S->class_name());
    }
    return S->as<Ellipsoid>();
}

/// The cut of ESO-A and ESO-B: the ellipsoid R with the measurement y.
struct Cutter {
    const ObserveData &d;
    bool liu;
    Ellipsoid V;
    double phi;
    Ellipsoid::StripMeasurement noise;

    Ellipsoid operator()(const Ellipsoid &R, const Tensor &y) const {
        const Tensor yc = y - V.q();
        return liu ? R.intersect_strip(d.C, noise, yc, 1.0).first
                   : R.intersect_strip(d.C, phi, yc, 1.0).first;
    }
};

/// The prediction A R + drift + W, the outer sum of trace-optimal weight.
Ellipsoid aux_predict(const ObserveData &d, const Ellipsoid &R, const Ellipsoid &W,
                      const Tensor &drift) {
    const Tensor S = d.A.matmul(R.Q()).matmul(d.A.matrix_transpose());
    const double sw = std::sqrt(W.Q().trace().item());
    const double p = sw / (std::sqrt(S.trace().item()) + sw);
    const int64_t n = d.A.shape()[0];
    const Tensor q = d.A.matmul(R.q().reshape(Shape{n, 1})).reshape(Shape{n}) + drift + W.q();
    return {q, S * (1.0 / (1.0 - p)) + W.Q() * (1.0 / p)};
}

/// The cut of the observer: the width phi of the strip and the noise of Liu et al.
Cutter aux_cutter(const ObserveData &d, bool liu) {
    const Ellipsoid V = aux_ellipsoid(d.V, "V");
    const double phi = std::sqrt(V.Q().svd()[1].max().item());
    return {d, liu, V, phi,
            Ellipsoid::StripMeasurement{V.Q(), V.Q().inv().cholesky().matrix_transpose()}};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<sets::Set> priv_observe_eso(const ObserveData &d, bool liu) {
    // 1. the disturbance, and the cut of the observer
    const Ellipsoid W = aux_ellipsoid(d.W, "W");
    const Cutter cut = aux_cutter(d, liu);
    // 2. the first estimate: X0 cut by y(0)
    Ellipsoid R = cut(aux_ellipsoid(d.X0, "X0"), d.y[0]);
    std::vector<sets::Set> out{sets::Set(R)};
    // 3. each step: the prediction, cut by the next measurement
    for (std::size_t k = 0; k + 1 < d.y.size(); ++k) {
        R = cut(aux_predict(d, R, W, d.drift[k]), d.y[k + 1]);
        out.emplace_back(R);
    }
    // 4. the estimates, one per measurement
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
