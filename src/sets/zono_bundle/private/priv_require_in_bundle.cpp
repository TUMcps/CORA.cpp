// priv_require_in_bundle - points that the operations of a bundle return lie in it
//
// The points come from the constrained zonotope of the bundle, whose offsets are rounded; what is
// proved, while the programs are checked, is that they lie in the intersection of the members, read
// exactly (priv_points_proved). Points of the empty set, NaN, are not checked.
//
// Syntax:
//           priv_require_in_bundle(bundle, points);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n
//           points - the points (N, n), or one point (n)
//
// See also: ZonoBundle::center, ZonoBundle::vertices, ZonoBundle::rand_point

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA does not check the points

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_require_proved.h"
#include "sets/zono_bundle/private/priv.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_require_in_bundle(const ZonoBundle &bundle, const Tensor &points) {
    // 1. checked: every point by factors of all members
    priv_require_proved([&] {
        const std::vector<double> x = points.data();
        // the empty set has no center
        return std::any_of(x.begin(), x.end(), [](double v) { return std::isnan(v); }) ||
               priv_points_proved(bundle.zonotopes(), priv_host_con_zonotope(bundle.con_zonotope()),
                                  points);
    });
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
