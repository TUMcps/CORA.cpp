// enclose_tight - a zonotope bundle that tightly encloses two bundles
//
// The vertices of the convex hull of both bundles are enclosed by one zonotope in the frame of
// every matrix W_i (the interval enclosure of the points W_i^+ v, mapped back by W_i) and by one
// zonotope around the principal axes of the points ("stursberg"); the bundle is their
// intersection.
//
// Syntax:
//           zB = zB1.enclose_tight(zB2, W);
//
// Inputs:
//           zB1 - a zonotope bundle of dimension n
//           zB2 - a zonotope bundle of dimension n
//           W - frames: matrices (n, n), possibly none
//
// Outputs:
//           zB - a bundle that contains both bundles; Error::dimension_mismatch if the bundles
//             or a frame do not have dimension n
//
// Guarantee: outer
//
// See also: enclose, convex_hull

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/encloseTight.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/con_zonotope/private/priv_held.h"

#include <string>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The zonotopes of the points V (N, n) in the frames: the box around them in the frame, mapped
/// back.
std::vector<Zonotope> aux_frame_zonotopes(const Tensor &V, const std::vector<Tensor> &W) {
    std::vector<Zonotope> Z;
    for (const Tensor &frame : W) {
        const Interval box = Interval::enclose_points(V.matmul(frame.pinv().matrix_transpose()));
        Z.push_back(Zonotope(box).linear_map(frame));
    }
    return Z;
}


/// The bundles as sets that another one is to hold.
std::vector<HeldSet> aux_held(const ZonoBundle &B1, const ZonoBundle &B2) {
    return {{priv_host_con_zonotope(B1.con_zonotope()), B1.zonotopes()},
            {priv_host_con_zonotope(B2.con_zonotope()), B2.zonotopes()}};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::enclose_tight are wrong.
void aux_check_inputs(const ZonoBundle &self, const ZonoBundle &S, const std::vector<Tensor> &W) {
    if (!(self.dim() == S.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the bundles have dimensions " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
    for (const Tensor &frame : W) {
        if (!(frame.shape().size() == 2 && frame.shape()[0] == self.dim() &&
              frame.shape()[1] == self.dim())) {
            CORA_FAIL(Error::dimension_mismatch, std::string("a frame must be (n, n)"));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::enclose_tight(const ZonoBundle &S, const std::vector<Tensor> &W) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S, W);
    }

    // 1. the vertices of the hull of both bundles
    const Tensor V = Polytope::enclose_points(
                         Tensor::concat({polytope().vertices(), S.polytope().vertices()}, 0))
                         .vertices();
    // 2. one zonotope per frame: the box around the points in the frame, mapped back
    std::vector<Zonotope> Z = aux_frame_zonotopes(V, W);
    // 3. and one around the principal axes of the points
    Z.push_back(Zonotope::enclose_points(V, "stursberg"));
    // 4. the bundle
    const ZonoBundle B(Z);
    // 5. checked: each member is proved to hold both; an empty one holds no point
    return linprog_checked() && !representsa("emptySet") && !S.representsa("emptySet")
               ? priv_proved_to_hold(B, aux_held(*this, S))
               : B;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
