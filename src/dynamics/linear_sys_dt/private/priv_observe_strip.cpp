// priv_observe_strip - the strip-based observers of a discrete-time linear system
//
// Each step predicts the zonotope, A R + B u + c + E W, and cuts it with the strips of the
// measurement, |C_i x - y_i| <= sigma_i, where y is the measurement minus the center of the box of
// V and sigma the radius of that box; then reduces it (Girard). The first estimate is X0 cut by
// y(0), unreduced. The strips are cut one by one (FRad-A by "alamo-FRad", VolMin-A by
// "alamo-volume", VolMin-B by "bravo", PRad-A by column i of its gain) or all at once (FRad-B by
// "wang-FRad" with E = the generators of W and F those of V, PRad-B to PRad-D by their gain) [1].
// Every cut encloses the intersection for any gain, so every estimate encloses the state. Raises
// Error::not_supported if X0, W or V are not zonotopes.
//
// Syntax:
//           std::vector<sets::Set> R = priv_observe_strip(d, alg);
//
// Inputs:
//           d - the data of the problem (priv_observe_data)
//           alg - FRadA, FRadB, VolMinA, VolMinB, PRadA, PRadB, PRadC or PRadD
//
// Outputs:
//           R - the zonotopes that enclose x(0), ..., x(K-1)
//
// See also: observe, zonotope.h (intersect_strip)
//
// References:
//    [1] M. Althoff, J. J. Rath. "Comparison of set-based techniques for guaranteed state
//        estimation of linear disturbed systems", Automatica 130, 2021, 109662.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/post.m
// CORA: contDynamics/@contDynamics/observe_stripBased.m
// CORA: contDynamics/@contDynamics/private/priv_observe_intersectionMethod_I.m
// CORA: contDynamics/@contDynamics/private/priv_observe_intersectionMethod_II.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_FRadA.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_FRadB.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_volMinA.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_volMinB.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_PRadA.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_PRadB.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_PRadC.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_PRadD.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_b.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_observe.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/vol_min_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/vol_min_b.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using sets::Zonotope;

/// How the strips cut: one by one by a method or the columns of a gain, or all at once.
struct Cut {
    bool one_by_one = true;
    std::string method;
    std::optional<Tensor> gain;
    std::optional<Zonotope::StripObserver> wang;
};

/// The cut of each observer.
Cut aux_cut(const alg::LinearObserve &alg, const ObserveData &d, const Zonotope &W,
            const Zonotope &V) {
    return std::visit(
        [&](const auto &a) -> Cut {
            using A = std::decay_t<decltype(a)>;
            if constexpr (std::is_same_v<A, alg::FRadA>) {
                return {true, "alamo-FRad", std::nullopt, std::nullopt};
            } else if constexpr (std::is_same_v<A, alg::VolMinA>) {
                return {true, "alamo-volume", std::nullopt, std::nullopt};
            } else if constexpr (std::is_same_v<A, alg::VolMinB>) {
                return {true, "bravo", std::nullopt, std::nullopt};
            } else if constexpr (std::is_same_v<A, alg::FRadB>) {
                // the generators as columns, as the observer of Wang et al. reads them
                return {false, "", std::nullopt,
                        Zonotope::StripObserver{W.generators().matrix_transpose(),
                                                V.generators().matrix_transpose(), d.A, d.C}};
            } else if constexpr (std::is_same_v<A, alg::PRadA>) {
                return {true, "", a.gain, std::nullopt};
            } else if constexpr (requires { a.gain; }) {
                return {false, "", a.gain, std::nullopt};
            } else {
                CORA_FAIL(Error::report_to_dev, std::string("not a strip-based observer"));
            }
        },
        alg);
}

/// The zonotope cut by the strips |C x - y| <= sigma; k is the step the set was predicted by.
Zonotope aux_intersect(const Zonotope &R, const ObserveData &d, const Tensor &y,
                       const Tensor &sigma, const Cut &cut, std::size_t k) {
    // all strips at once
    if (!cut.one_by_one) {
        if (!cut.wang) {
            return R.intersect_strip(d.C, sigma, y, *cut.gain);
        }
        // the observer of Wang et al. reads the state matrix, of a nonlinear system at R
        Zonotope::StripObserver wang = *cut.wang;
        if (d.linearize) {
            wang.A = d.linearize(R, k).A;
        }
        return R.intersect_strip(d.C, sigma, y, wang);
    }
    // one strip after the other, each by the method or its column of the gain
    Zonotope out = R;
    for (int64_t i = 0; i < d.C.shape()[0]; ++i) {
        const Tensor Ci = d.C.slice(0, i, i + 1), si = sigma.slice(0, i, i + 1);
        const Tensor yi = y.slice(0, i, i + 1);
        out = cut.gain ? out.intersect_strip(Ci, si, yi, cut.gain->slice(1, i, i + 1))
                       : out.intersect_strip(Ci, si, yi, cut.method);
    }
    return out;
}

/// The zonotopes of the sets, the radius of the box of V, the cut and the reduction order.
struct Setup {
    Zonotope X0, W, V;
    Tensor sigma;
    Cut cut;
    int order;
};

/// The setup of the observer.
Setup aux_setup(const ObserveData &d, const alg::LinearObserve &alg) {
    const int64_t n = d.A.shape()[0], p = d.C.shape()[0];
    const Zonotope W = priv_observe_zonotope(d.W, d.A, n, "W");
    const Zonotope V = priv_observe_zonotope(d.V, d.A, p, "V");
    const int order = std::visit(
        [](const auto &a) {
            if constexpr (requires { a.zonotope_order; }) {
                return a.zonotope_order;
            } else {
                return 1;
            }
        },
        alg);
    return {priv_observe_zonotope(d.X0, d.A, n, "X0"),
            W,
            V,
            V.generators().abs().sum(0),
            aux_cut(alg, d, W, V),
            order};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<sets::Set> priv_observe_strip(const ObserveData &d, const alg::LinearObserve &alg) {
    // 1. the zonotopes, the strips of the box of V, the cut and the order of the observer
    const Setup s = aux_setup(d, alg);
    // 2. the first estimate: X0 cut by y(0)
    Zonotope R = aux_intersect(s.X0, d, d.y[0] - s.V.center(), s.sigma, s.cut, 0);
    std::vector<sets::Set> out{sets::Set(R)};
    // 3. each step: the prediction, cut by the next measurement, reduced
    for (std::size_t k = 0; k + 1 < d.y.size(); ++k) {
        const Zonotope predicted =
            (d.predict ? d.predict(R, k) : R.linear_map(d.A).plus(d.drift[k])).plus(s.W);
        R = aux_intersect(predicted, d, d.y[k + 1] - s.V.center(), s.sigma, s.cut, k)
                .reduce(s.order);
        out.emplace_back(R);
    }
    // 4. the estimates, one per measurement
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
