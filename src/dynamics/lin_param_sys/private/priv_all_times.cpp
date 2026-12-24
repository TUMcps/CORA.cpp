// priv_all_times - the sets of a linear parametric system with varying parameters at all times
//
// The first run goes from the initial set over the horizon, k0 steps. A second run goes from a box
// I that holds the initial set, until its set at the end of step K lies in I, and K steps beyond
// k0: then the state after every multiple of K steps lies in I, and every state after the horizon
// in one of the last K windows of the second run [1]. The theorem holds for every box and every K;
// the box here is the interval hull of the initial set and of the sets of the first run, enlarged
// about its center. The two tests use the hulls of CORALean at round-to-nearest (radius: the sum
// of |G| from the last generator to the first).
//
// Syntax:
//           priv_all_times(sys, R0, U, u_trans, alg, out);
//
// Inputs:
//           sys - a linear parametric system whose parameters vary
//           R0 - initial set
//           U - input set without its center
//           u_trans - the constant input (m)
//           alg - the algorithm
//           out - the reach set of the first run, k0 sets over the steps
//
// Outputs:
//           out - K further sets over the steps: every state at a time after (k0 + K) time_step
//             lies in one of the last K sets; Error::reach_set_explosion is raised if the sets from
//             the box do not return to it within max(k0, 1000) steps
//
// See also: priv_one_param.h, LinParamSys::reach
//
// References:
//    [1] CORALean, ContDynamics/LinParamSys/Theorems/ReachZonoUnboundedFloatOuter.lean,
//        theorem LinParamSys.reachZonoUnboundedFloat_outer.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   24-December-2026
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

/// The first box is the hull of the first run enlarged by this factor about its center: room for
/// the sets from it to return while the part of the box itself still decays.
constexpr double kBoxFactor = 2.0;

/// The steps a box gets to be returned to, if the first run has fewer.
constexpr int kReturnSteps = 1000;

/// A box on the host.
struct Box {
    std::vector<double> lo, hi;
};

/// The interval hull of Z: center -+ radius.
Box aux_hull(const Zonotope &Z) {
    const std::vector<double> c = Z.center().data(), G = Z.generators().data();
    const std::size_t n = c.size(), h = n == 0 ? 0 : G.size() / n;
    Box box{c, c};
    for (std::size_t i = 0; i < n; ++i) {
        double radius = 0.0;
        for (std::size_t j = h; j-- > 0;) {
            radius = std::abs(G[j * n + i]) + radius;
        }
        box.lo[i] = c[i] - radius;
        box.hi[i] = c[i] + radius;
    }
    return box;
}

/// The hull of R0 and of the sets, enlarged by kBoxFactor about its center.
Box aux_box_of(const Zonotope &R0, const std::vector<Zonotope> &sets) {
    Box box = aux_hull(R0);
    for (const Zonotope &S : sets) {
        const Box of = aux_hull(S);
        for (std::size_t i = 0; i < box.lo.size(); ++i) {
            box.lo[i] = std::min(box.lo[i], of.lo[i]);
            box.hi[i] = std::max(box.hi[i], of.hi[i]);
        }
    }
    for (std::size_t i = 0; i < box.lo.size(); ++i) {
        const double c = (box.lo[i] + box.hi[i]) * 0.5,
                     r = (box.hi[i] - box.lo[i]) * 0.5 * kBoxFactor;
        box.lo[i] = c - r;
        box.hi[i] = c + r;
    }
    return box;
}

/// Whether the interval hull of Z lies in the box.
bool aux_holds(const Box &box, const Zonotope &Z) {
    const Box of = aux_hull(Z);
    for (std::size_t i = 0; i < box.lo.size(); ++i) {
        if (!(box.lo[i] <= of.lo[i] && of.hi[i] <= box.hi[i])) {
            return false;
        }
    }
    return true;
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

/// Raises: no box that returns.
void aux_no_return(int steps) {
    CORA_FAIL(Error::reach_set_explosion,
              "the sets from the box of all_times do not return to it within " +
                  std::to_string(steps) +
                  " steps; take a longer t_final, a smaller time_step or a higher zonotope_order");
}

/// The steps of the second run after its first step R, until the set at the end of a step K lies in
/// the box and K steps beyond the `first` ones; the sets of the steps first + 1 to first + K are
/// appended to out.
void aux_windows(const Box &box, LinParamStep R, alg::LinParamStandard options, int first,
                 ReachSet<> &out) {
    const int limit = std::max(first, kReturnSteps);
    int K = 0; // the steps after which the sets have returned, 0 while they have not
    for (int k = 0; K == 0 || k < first + K; ++k) {
        if (k > 0) {
            R = priv_one_param_next(R, options);
        }
        if (K == 0 && aux_holds(box, *R.time_point)) {
            K = k + 1;
            // the sets at the step ends serve the test only
            options.comp_time_point = false;
        } else if (K == 0 && k + 1 >= limit) {
            aux_no_return(limit);
        }
        if (k >= first) {
            out.time_interval.push_back(R.time_interval);
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_all_times(const LinParamSys &sys, const Zonotope &R0, const Zonotope &U,
                    const Tensor &u_trans, const alg::LinParamStandard &alg, ReachSet<> &out) {
    // 1. the box around the first run, which holds the initial set
    const Box box = aux_box_of(R0, out.time_interval);
    const int first = static_cast<int>(out.time_interval.size());
    // 2. the first step of the second run, from the box, with the set at its end
    alg::LinParamStandard from_box = alg;
    from_box.comp_time_point = true;
    const LinParamStep R =
        priv_one_param_first(sys, aux_box_set(box, R0.center()), U, u_trans, from_box);
    // 3. until a set returns to the box; the windows after the horizon are kept
    aux_windows(box, R, from_box, first, out);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
