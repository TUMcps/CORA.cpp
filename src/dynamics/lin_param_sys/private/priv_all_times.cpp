// priv_all_times - the sets of a linear parametric system with varying parameters at all times
//
// The first run goes from the initial set over the horizon, k0 steps. A second run goes from a box
// I that holds the initial set, over K steps more. If its set after K steps lies in I, so does the
// state after every multiple of K steps, and every state after the horizon lies in one of the last
// K windows of the second run [1]. The box and K are inputs: a box that does not return to itself
// gives an error and no sets. The hulls of the two tests are those of CORALean at round-to-nearest
// (radius: the sum of |G| from the last generator to the first).
//
// Syntax:
//           priv_all_times(sys, R0, U, u_trans, t_final, alg, out);
//
// Inputs:
//           sys - a linear parametric system whose parameters vary
//           R0 - initial set
//           U - input set without its center
//           u_trans - the constant input (m)
//           t_final - horizon of the first run
//           alg - the algorithm, with invariant_box (2, n) and invariant_steps K
//           out - the reach set of the first run, k0 sets over the steps
//
// Outputs:
//           out - K further sets over the steps: every state at a time after (k0 + K) time_step
//             lies in one of the last K sets
//
// See also: priv_one_param.h, LinParamSys::reach
//
// References:
//    [1] CORALean, ContDynamics/LinParamSys/Theorems/ReachZonoUnboundedFloatOuter.lean,
//        theorem LinParamSys.reachZonoUnboundedFloat_outer.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/post.m
// CORALean: ContDynamics/LinParamSys/Operations/ReachZonoUnboundedFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/algorithms/lin_param_standard.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_param_sys/private/priv.h"
#include "dynamics/lin_param_sys/private/priv_one_param.h"
#include "dynamics/linear_sys/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box of the options on the host: its lower bounds, then its upper ones.
struct Box {
    std::vector<double> lo, hi;
};

/// The box in the rows of `bounds` (2, n).
Box aux_box(const Tensor &bounds) {
    const std::vector<double> v = bounds.data();
    const std::ptrdiff_t n = std::ptrdiff_t(v.size() / 2);
    return {{v.begin(), v.begin() + n}, {v.begin() + n, v.end()}};
}

/// The box as a zonotope: its center, and one generator per coordinate, the zero ones among
/// them.
Zonotope aux_box_set(const Box &box, const Tensor &like) {
    const std::size_t n = box.lo.size();
    std::vector<double> c(n), G(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        c[i] = (box.lo[i] + box.hi[i]) * 0.5;
        G[i * n + i] = std::max(box.hi[i] - c[i], c[i] - box.lo[i]);
    }
    return Zonotope(Tensor::like(like, c, {int64_t(n)}),
                    Tensor::like(like, G, {int64_t(n), int64_t(n)}));
}

/// Whether the interval hull of Z lies in the box.
bool aux_holds(const Box &box, const Zonotope &Z) {
    const std::vector<double> c = Z.center().data(), G = Z.generators().data();
    const std::size_t n = c.size(), h = n == 0 ? 0 : G.size() / n;
    for (std::size_t i = 0; i < n; ++i) {
        double radius = 0.0;
        for (std::size_t j = h; j-- > 0;) {
            radius = std::abs(G[j * n + i]) + radius;
        }
        if (!(box.lo[i] <= c[i] - radius && c[i] + radius <= box.hi[i])) {
            return false;
        }
    }
    return true;
}

/// The steps of the second run after its first step R: raises unless the set at the end of step K
/// lies in the box, and appends the sets of the steps first + 1 to first + K to out.
void aux_windows(const Box &box, LinParamStep R, alg::LinParamStandard options, int first,
                 ReachSet<> &out) {
    const int K = options.invariant_steps;
    for (int k = 0; k < first + K; ++k) {
        if (k > 0) {
            R = priv_one_param_next(R, options);
        }
        if (k + 1 == K && !aux_holds(box, *R.time_point)) {
            CORA_FAIL(Error::wrong_value,
                      std::string("the sets from invariant_box do not return to it after "
                                  "invariant_steps: enlarge the box or the number of steps"));
        }
        // the set at a step end serves the test only
        options.comp_time_point = k + 1 < K;
        if (k >= first) {
            out.time_interval.push_back(R.time_interval);
        }
    }
}

/// The box in the rows of `bounds`; raises unless it holds R0.
Box aux_box_around(const Tensor &bounds, const Zonotope &R0) {
    Box box = aux_box(bounds);
    if (!aux_holds(box, R0)) {
        CORA_FAIL(Error::wrong_value, std::string("invariant_box does not hold the initial set"));
    }
    return box;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_all_times(const LinParamSys &sys, const Zonotope &R0, const Zonotope &U,
                    const Tensor &u_trans, double t_final, const alg::LinParamStandard &alg,
                    ReachSet<> &out) {
    // 1. the box, which holds the initial set
    const Box box = aux_box_around(*alg.invariant_box, R0);
    // 2. the first step of the second run, from the box, with the set at its end
    alg::LinParamStandard from_box = alg;
    from_box.comp_time_point = true;
    const LinParamStep R =
        priv_one_param_first(sys, aux_box_set(box, R0.center()), U, u_trans, from_box);
    // 3. its K-th set lies in the box; the windows after the horizon are kept
    aux_windows(box, R, from_box, priv_num_steps(t_final, alg.time_step), out);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
