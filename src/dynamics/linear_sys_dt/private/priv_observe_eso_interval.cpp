// priv_observe_eso_interval - the observers ESO-C and ESO-D: a Luenberger observer in an ellipsoid
//
// The observer x+ = A x + drift + q_W + L (y - q_V - C x) starts at the center of X0. Its error
// stays in the ellipsoid e'P e <= m(k), which the certificate of priv_least_amplification gives:
//
//           m(k+1) = (1 - l) m(k) + 2 g,   Q >= l P,
//
// as the ellipsoids W = q_W + E b and V = q_V + F c have |b|, |c| <= 1. The estimate is the box of
// that ellipsoid around x, of the radii sqrt(m(k) (P^-1)_ii). Q is the inverse of the covariance of
// the errors, from the disturbance for ESO-C [1], from the noise too for ESO-D [2]. The rate l is
// computed from the inequality at a g 1% above the one of the solver, so that the bound holds
// whatever the accuracy of P and L.
//
// Syntax:
//           std::vector<sets::Set> R = priv_observe_eso_interval(d, noise, gain);
//
// Inputs:
//           d - the measurements, the known parts of each step and the ellipsoids X0, W and V
//           noise - whether the covariance counts the noise: ESO-D, else ESO-C
//           gain - the observer gain L (n, p), or none: it is computed
//
// Outputs:
//           R - the estimates, one interval per measurement
//
// See also: observe, priv_observe_eso, priv_observe_gain_h_inf
//
// References:
//    [1] N. Loukkas, J. J. Martinez, N. Meslem. "Set-membership observer design based on
//        ellipsoidal invariant sets", IFAC-PapersOnLine 50(1), 2017, pp. 6471-6476.
//    [2] J. J. Martinez, N. Loukkas, N. Meslem. "H-infinity set-membership observer design for
//        discrete-time LPV systems", International Journal of Control 93(10), 2020, pp. 2314-2325.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_ESO_C.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_ESO_D.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_ESO_C.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_ESO_D.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using sets::Ellipsoid;


// The certificate ---------------------------------------------------------------------------------

/// The certificate of the observer: V(e+) <= (1 - rate) V(e) + growth with V(e) = e'P e.
struct Certificate {
    Tensor L, P;
    double rate, growth;
};

/// The covariance X = M X M' + W of a contracting recursion, by doubling, plus a small ridge.
Tensor aux_covariance(const Tensor &M, const Tensor &W) {
    Tensor X = W, power = M;
    for (int k = 0; k < 60 && power.abs().max().item() > machine_eps(); ++k) {
        X = X + power.matmul(X).matmul(power.matrix_transpose());
        power = power.matmul(power);
    }
    const double mean = X.trace().item() / double(X.shape()[0]);
    return X + X.eye_like(X.shape()[0]) * (mean > 0.0 ? numerics::kObserverRidge * mean : 1.0);
}

/// The largest l with Q >= l P, P positive definite.
double aux_rate(const Tensor &Q, const Tensor &P) {
    const auto [values, vectors] = P.eigh();
    const Tensor root = vectors.divide(values.sqrt().matrix_transpose());
    return root.matrix_transpose().matmul(Q).matmul(root).eigh().first.min().item();
}

/// The largest Q with V(e+) - V(e) <= -e'Q e + g |b|^2 for e+ = M e + B b (Schur complement).
Tensor aux_largest(const Tensor &M, const Tensor &B, const Tensor &P, double g) {
    const Tensor PM = P.matmul(M), BPM = B.matrix_transpose().matmul(PM);
    const Tensor rest = B.eye_like(B.shape()[1]) * g - B.matrix_transpose().matmul(P).matmul(B);
    return P - M.matrix_transpose().matmul(PM) - BPM.matrix_transpose().matmul(rest.solve(BPM));
}

/// The certificate for the generators E (n, m) and F (p, q) of W and V.
Certificate aux_certificate(const ObserveData &d, const Tensor &E, const Tensor &F, bool noise,
                            const std::optional<Tensor> &gain) {
    // 1. a first observer, for Q = I
    const Amplification first =
        priv_least_amplification(d.A, d.C, E, F, d.A.eye_like(d.A.shape()[0]), gain);
    // 2. Q from the covariance of its error
    const auto closed = [&](const Tensor &L) { return d.A - L.matmul(d.C); };
    Tensor W = E.matmul(E.matrix_transpose());
    if (noise) {
        const Tensor LF = first.L.matmul(F);
        W = W + LF.matmul(LF.matrix_transpose());
    }
    const Tensor Q = aux_covariance(closed(first.L), W).inv();
    // 3. the observer for that Q
    const Amplification r = priv_least_amplification(d.A, d.C, E, F, Q, gain);
    // 4. the rate, from the inequality at a slightly larger g
    const double g = numerics::kObserverSlack * r.g;
    const Tensor B = Tensor::concat({E, r.L.matmul(F).negative()}, 1);
    return {r.L, r.P, aux_rate(aux_largest(closed(r.L), B, r.P, g), r.P), 2.0 * g};
}


// The observer ------------------------------------------------------------------------------------

/// The observer: its certificate, the centers of W and V, the radii of the ellipsoid of level 1,
/// the state and the level.
struct Observer {
    Certificate c;
    Tensor w, v, unit, x;
    double level;
};

/// The observer at the center of X0, with the largest value of e'P e over X0.
Observer aux_start(const ObserveData &d, bool noise, const std::optional<Tensor> &gain) {
    const Ellipsoid X0 = priv_observe_ellipsoid(d.X0, "X0"), W = priv_observe_ellipsoid(d.W, "W"),
                    V = priv_observe_ellipsoid(d.V, "V");
    const auto columns = [](const Ellipsoid &S) { return S.generators().matrix_transpose(); };
    const Certificate c = aux_certificate(d, columns(W), columns(V), noise, gain);
    const Tensor unit = c.P.inv().diagonal().reshape({d.A.shape()[0]}).sqrt();
    // the level
    const Tensor G = columns(X0);
    const double level = G.matrix_transpose().matmul(c.P).matmul(G).eigh().first.max().item();
    return {c, W.q(), V.q(), unit, X0.q(), level};
}

/// One step with the measurement y(k): the estimate of the next state.
sets::Interval aux_step(const ObserveData &d, Observer &o, std::size_t k) {
    const int64_t n = d.A.shape()[0], p = d.C.shape()[0];
    const Tensor x = o.x.reshape({n, 1});
    const Tensor off = (d.y[k] - o.v).reshape({p, 1}) - d.C.matmul(x);
    o.x = (d.A.matmul(x) + o.c.L.matmul(off)).reshape({n}) + d.drift[k] + o.w;
    o.level = (1.0 - o.c.rate) * o.level + o.c.growth;
    const Tensor radius = o.unit * std::sqrt(o.level);
    return {o.x - radius, o.x + radius};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<sets::Set> priv_observe_eso_interval(const ObserveData &d, bool noise,
                                                 const std::optional<Tensor> &gain) {
    // 1. the observer at the first measurement
    Observer o = aux_start(d, noise, gain);
    // 2. the first estimate: the box of X0
    std::vector<sets::Set> out{sets::Set(priv_observe_ellipsoid(d.X0, "X0").interval())};
    // 3. each step
    for (std::size_t k = 0; k + 1 < d.y.size(); ++k) {
        out.emplace_back(aux_step(d, o, k));
    }
    // 4. the estimates, one per measurement
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
