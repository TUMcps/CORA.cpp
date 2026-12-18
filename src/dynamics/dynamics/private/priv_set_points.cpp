// priv_set_points - points of a set for the samplings of simulate_random: extreme or inside
//
// Inside: the set's rand_point. Extreme: the "extreme" points of the classes that have them
// (Zonotope, an Interval as its zonotope, ConZonotope, Ellipsoid, Capsule, Polytope); other
// classes raise Error::not_supported.
//
// Syntax:
//           Tensor P = priv_set_points(S, N, extreme, rng);
//
// Inputs:
//           S - the set
//           N - the number of points, at least 1
//           extreme - whether the points are extreme points
//           rng - the random generator
//
// Outputs:
//           P - the points as rows (N, n)
//
// See also: priv_random_standard, priv_random_rrt

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: randPoint(S, N, 'extreme') over the classes, as the samplings call it

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/dynamics/private/priv_simulate_random.h"

#include <cstdint>

namespace cora::dynamics::priv {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// N extreme points of a set of a class that has them; Error::not_supported for another class.
Tensor aux_extreme(const sets::Set &S, int64_t N, Rng &rng) {
    if (S.is<sets::Zonotope>()) {
        return S.as<sets::Zonotope>().rand_point(N, "extreme", rng);
    }
    if (S.is<sets::Interval>()) {
        return sets::Zonotope(S.as<sets::Interval>()).rand_point(N, "extreme", rng);
    }
    if (S.is<sets::ConZonotope>()) {
        return S.as<sets::ConZonotope>().rand_point(N, "extreme", rng);
    }
    if (S.is<sets::Ellipsoid>()) {
        return S.as<sets::Ellipsoid>().rand_point(N, "extreme", rng);
    }
    if (S.is<sets::Capsule>()) {
        return S.as<sets::Capsule>().rand_point(N, "extreme", rng);
    }
    if (S.is<sets::Polytope>()) {
        return S.as<sets::Polytope>().rand_point(N, "extreme", rng);
    }
    CORA_FAIL(Error::not_supported,
              "extreme points of a " + S.class_name() +
                  " are not supported; use a Zonotope, Interval, ConZonotope, Ellipsoid, Capsule "
                  "or Polytope");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_set_points(const sets::Set &S, int64_t N, bool extreme, Rng &rng) {
    // 1. points inside: the set's own draws; extreme points of the classes that have them
    return extreme ? aux_extreme(S, N, rng) : S->rand_point(N, rng);
}

} // namespace cora::dynamics::priv

// ---------------------------------------  END OF CODE  ---------------------------------------- //
