// priv_observe_ropo - the observer "ropo" and the smoother "rauch_tung_striebel"
//
// ROPO keeps a parallelotope {c + T a | a in [-1, 1]^n}. A step maps it by A, adds the drift and
// W, reduces it to n generators and cuts it by the strip |C_i x - y_i| <= sigma_i of each output:
// the strip is tightened to the values the parallelotope takes, the generators are shortened to
// what the strip leaves, and one pair of facets is replaced by the strip where that lowers the
// volume [1]. Each cut set holds every point of the set that the strip holds. The smoother [2]
// estimates points: a Kalman filter with the covariances of the generators of X0, W and V (a
// third of a generator is one standard deviation), then a backward pass.
//
// Syntax:
//           std::vector<sets::Set> R = priv_observe_ropo(data, reduction_technique);
//           std::vector<sets::Set> R = priv_observe_rauch_tung_striebel(data);
//
// Inputs:
//           data - the prediction, the measurements and the sets (priv_observe_data)
//           reduction_technique - the reduction of the prediction to a parallelotope
//
// Outputs:
//           R - one set per measurement (ROPO) or one point per measurement (smoother)
//
// See also: priv.h, priv_observe_strip.cpp
//
// References:
//    [1] A. Vicino, G. Zappa. "Sequential approximation of feasible parameter sets for
//        identification with set membership uncertainty", IEEE TAC 41(6), 1996.
//    [2] H. E. Rauch, F. Tung, C. T. Striebel. "Maximum likelihood estimates of linear dynamic
//        systems", AIAA Journal 3(8), 1965.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_ROPO.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_RauchTungStriebel.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The sets ----------------------------------------------------------------------------------------

using sets::Zonotope;

/// The parallelotope {center + T a}: the center (n) and the edges T (n, n), one per column.
struct Parallelotope {
    Tensor center, T;
};

/// Z reduced to n generators, as a parallelotope.
Parallelotope aux_parallelotope(const Zonotope &Z, const std::string &technique) {
    const Zonotope R = Z.reduce(technique, 1);
    const int64_t n = R.center().size(0);
    Tensor G = R.generators();
    if (G.size(0) < n) {
        G = Tensor::concat({G, G.full_like({n - G.size(0), n}, 0.0)}, 0);
    }
    return {R.center(), G.matrix_transpose()};
}

/// The parallelotope of n + 1 strips: the facets of `P` and the strip |p x - c| <= 1; a smaller
/// volume replaces a pair of facets by the strip.
Parallelotope aux_replace_facets(const Parallelotope &P, const Tensor &p, const Tensor &c) {
    // the facet whose edge the strip cuts most
    const Tensor along = p.expand_dims(0).matmul(P.T).squeeze(0);
    const int64_t best = int64_t(along.argmax(-1).item());
    const double width = along.slice(0, best, best + 1).item();
    if (!(width > 1.0)) {
        return P;
    }
    const Tensor t = P.T.slice(1, best, best + 1).squeeze(1) * (1.0 / width);
    const Tensor shift = c - p.expand_dims(0).matmul(P.center.expand_dims(1)).squeeze(1);
    const Tensor center = P.center + t.multiply(shift);
    // t_i - (p t_i) t for the other edges, t for the one replaced
    const Tensor T = P.T - t.expand_dims(1).matmul(along.expand_dims(0));
    const Tensor replaced =
        Tensor::concat({T.slice(1, 0, best), t.expand_dims(1), T.slice(1, best + 1, T.size(1))}, 1);
    return {center, replaced};
}

/// P cut by the strip |p x - c| <= 1; P itself where the strip misses it.
Parallelotope aux_cut_strip(const Parallelotope &P, const Tensor &p, const Tensor &c) {
    // 1. the edges turned so that p grows along each, and the range of p x - c over P
    const Tensor along = p.expand_dims(0).matmul(P.T).squeeze(0);
    const Tensor zero = along.full_like(along.shape(), 0.0);
    const Tensor one = along.full_like(along.shape(), 1.0);
    const Tensor sign = Tensor::where(along.greater_equal(zero), one, one * -1.0);
    const Tensor T = P.T.multiply(sign.expand_dims(0));
    const Tensor K = along.abs();
    const Tensor at = p.expand_dims(0).matmul(P.center.expand_dims(1)).squeeze(1) - c;
    const Tensor hi = at + K.sum(0, true);
    const Tensor lo = at - K.sum(0, true);
    // 2. the strip tightened to those values: |p' x - c'| <= 1
    const Tensor unit = hi.full_like(hi.shape(), 1.0);
    const Tensor rop = hi.minimum(unit);
    const Tensor ron = (lo * -1.0).minimum(unit);
    if (!((rop + ron).item() > 0.0)) {
        return P;
    }
    const Tensor scale = 2.0 / (rop + ron);
    const Tensor tight_p = p.multiply(scale);
    const Tensor tight_c = (c + (rop - ron) * 0.5).multiply(scale);
    // 3. the part [-rn, rp] of each edge that the strip leaves
    const Tensor moving = K.greater(zero);
    const Tensor safe = Tensor::where(moving, K, one);
    const Tensor up = (one.multiply(1.0 - lo)).divide(safe) - one;
    const Tensor down = (one.multiply(1.0 + hi)).divide(safe) - one;
    const Tensor rp = Tensor::where(moving, up.minimum(one), one);
    const Tensor rn = Tensor::where(moving, down.minimum(one), one);
    if (!((rp + rn).min().item() >= 0.0)) {
        return P;
    }
    const Tensor center = P.center + T.matmul(((rp - rn) * 0.5).expand_dims(1)).squeeze(1);
    const Parallelotope cut{center, T.multiply(((rp + rn) * 0.5).expand_dims(0))};
    // 4. the smaller parallelotope of the facets and the strip
    return aux_replace_facets(cut, tight_p, tight_c);
}

/// The centers of the noise of V, and the radius of its box.
std::pair<Tensor, Tensor> aux_box(const Zonotope &V) {
    return {V.center(), V.generators().abs().sum(0)};
}

/// The covariance G' G / 9 of the generators G (h, d) of a zonotope with the center 0.
Tensor aux_covariance(const Zonotope &Z, const char *what) {
    if (!(Z.center().abs().max().item() == 0.0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the center of ") + what + " must be 0 for rauch_tung_striebel");
    }
    const Tensor &G = Z.generators();
    return G.matrix_transpose().matmul(G) * (0.33 * 0.33);
}


// The observers -----------------------------------------------------------------------------------

/// The estimates of ropo.
std::vector<sets::Set> aux_ropo(const ObserveData &d, const std::string &technique) {
    // 1. the sets as zonotopes, and the strips of the box of V
    const int64_t n = d.A.shape()[0], p = d.C.shape()[0];
    const Zonotope W = priv_observe_zonotope(d.W, d.A, n, "W");
    const auto [center, sigma] = aux_box(priv_observe_zonotope(d.V, d.A, p, "V"));
    for (int64_t i = 0; i < p; ++i) {
        if (!(sigma.slice(0, i, i + 1).item() > 0.0)) {
            CORA_FAIL(Error::wrong_value, "ropo needs noise in every output: V of full box");
        }
    }
    const Tensor C = d.C.divide(sigma.expand_dims(1));
    // 2. the first estimate is X0
    Zonotope R = priv_observe_zonotope(d.X0, d.A, n, "X0");
    std::vector<sets::Set> out{sets::Set(R)};
    // 3. each step: predict, reduce to a parallelotope, cut by each output
    for (std::size_t k = 0; k + 1 < d.y.size(); ++k) {
        const Zonotope predicted = R.linear_map(d.A).plus(d.drift[k]).plus(W);
        Parallelotope P = aux_parallelotope(predicted, technique);
        const Tensor y = (d.y[k + 1] - center).divide(sigma);
        for (int64_t i = 0; i < p; ++i) {
            P = aux_cut_strip(P, C.slice(0, i, i + 1).squeeze(0), y.slice(0, i, i + 1));
        }
        R = Zonotope(P.center, P.T.matrix_transpose());
        out.emplace_back(R);
    }
    return out;
}

/// The estimates of the smoother.
std::vector<sets::Set> aux_smooth(const ObserveData &d) {
    // 1. the covariances and the first state
    const int64_t n = d.A.shape()[0], p = d.C.shape()[0];
    const Tensor Sw = aux_covariance(priv_observe_zonotope(d.W, d.A, n, "W"), "W");
    const Tensor Sv = aux_covariance(priv_observe_zonotope(d.V, d.A, p, "V"), "V");
    const Zonotope X0 = priv_observe_zonotope(d.X0, d.A, n, "X0");
    const Tensor At = d.A.matrix_transpose(), Ct = d.C.matrix_transpose();
    // 2. the Kalman filter: predicted xa with covariance M, estimate xe with covariance P
    const Tensor &G0 = X0.generators();
    std::vector<Tensor> xa{X0.center()}, xe{X0.center()};
    std::vector<Tensor> M{Sw}, P{G0.matrix_transpose().matmul(G0) * (0.33 * 0.33)};
    for (std::size_t k = 1; k < d.y.size(); ++k) {
        xa.push_back(d.A.matmul(xe.back().expand_dims(1)).squeeze(1) + d.drift[k - 1]);
        M.push_back(d.A.matmul(P.back()).matmul(At) + Sw);
        const Tensor K = M.back().matmul(Ct).matmul((d.C.matmul(M.back()).matmul(Ct) + Sv).pinv());
        P.push_back(M.back() - K.matmul(d.C).matmul(M.back()));
        const Tensor innovation = d.y[k] - d.C.matmul(xa.back().expand_dims(1)).squeeze(1);
        xe.push_back(xa.back() + K.matmul(innovation.expand_dims(1)).squeeze(1));
    }
    // 3. the backward pass with the predicted covariance of each next step
    std::vector<Tensor> xs = xe;
    for (std::size_t k = xs.size() - 1; k-- > 0;) {
        const Tensor G = P[k].matmul(At).matmul(M[k + 1].pinv());
        xs[k] = xe[k] + G.matmul((xs[k + 1] - xa[k + 1]).expand_dims(1)).squeeze(1);
    }
    // 4. the estimates as points
    std::vector<sets::Set> out;
    out.reserve(xs.size());
    for (const Tensor &x : xs) {
        out.emplace_back(Zonotope(x, x.full_like({0, n}, 0.0)));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<sets::Set> priv_observe_ropo(const ObserveData &d, const std::string &technique) {
    // 1. predict, reduce and cut per step
    return aux_ropo(d, technique);
}

std::vector<sets::Set> priv_observe_rauch_tung_striebel(const ObserveData &d) {
    // 1. the filter forward, then the pass backward
    return aux_smooth(d);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
