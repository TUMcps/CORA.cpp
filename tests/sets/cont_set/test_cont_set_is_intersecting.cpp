// test_cont_set_is_intersecting - is_intersecting of two sets: tol and the dimensions are checked
//
// dimensions are checked

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   16-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/isIntersecting.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/level_set/level_set_testing.h"
#include "testing.h"
#include "unregistered_set.h"

#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A negative tol and different dimensions are refused; a pair without an entry is noops.
void the_tolerance_is_checked() {
    const Zonotope Z = Zonotope(Tensor({1.0, 0.0}), Tensor({{0.5, 0.0}, {0.0, 0.5}})),
                   Z3 = Zonotope(Tensor({1.0, 0.0, 0.0}),
                                 Tensor({{0.5, 0.0, 0.0}, {0.0, 0.5, 0.0}}));
    const Interval I = Interval(test::vec({0, -1}), test::vec({1, 1}));
    check(test::raises([&] { is_intersecting(Z, I, -1.0); }, Error::wrong_value), "tol -1");
    check(test::raises([&] { is_intersecting(Z, Z3); }, Error::dimension_mismatch),
          "dimensions 2 and 3");
    const test::UnregisteredSet U;
    check(test::raises([&] { is_intersecting(Z, U); }, Error::noops), "no pair: noops");
    check(is_intersecting(Z, I), "zonotope and interval: the pair is registered");
    ChecksScope off(false);
    check(test::raises([&] { is_intersecting(Z, U, -1.0); }, Error::noops),
          "the checks off skip tol");
}

/// The pairs of CORA's tests that the registry answers: the empty set meets nothing, the whole
/// space every set, a level set and a polygon decide through the other set, a polynomial zonotope
/// and an interval, a constrained zonotope and a bundle.
void the_pairs_completed_from_cora() {
    const Zonotope near(test::vec({0.7, 0.7}), Tensor({{0.2, 0.0}, {0.0, 0.2}})),
        far(test::vec({9.5, 9.5}), Tensor({{0.2, 0.0}, {0.0, 0.2}}));
    const Interval box(test::vec({0, 0}), test::vec({1, 1}));
    const Polytope poly(box);
    const ConZonotope cz(near);
    const ZonoBundle zb(std::vector<Zonotope>{near});
    const PolyZonotope pz(near);
    const Ellipsoid E(test::vec({0.0, 0.0}), Tensor({{4.0, 0.0}, {0.0, 4.0}}));
    const Capsule cap(test::vec({1.0, 0.0}));
    const ConPolyZono cpz(near);
    // the empty set meets nothing, the whole space every nonempty set
    const EmptySet O(2);
    const Fullspace F(2);
    check(!is_intersecting(O, poly) && !is_intersecting(O, cz) && !is_intersecting(O, zb) &&
              !is_intersecting(O, pz) && !is_intersecting(O, E) && !is_intersecting(O, cpz) &&
              !is_intersecting(O, Polygon(box)) && !is_intersecting(pz, O),
          "the empty set meets nothing");
    check(is_intersecting(F, poly) && is_intersecting(F, cz) && is_intersecting(F, zb),
          "the whole space meets a polytope, a constrained zonotope, a bundle");
    check(is_intersecting(F, pz) && is_intersecting(F, E) && is_intersecting(F, cpz),
          "the whole space meets a polynomial zonotope, an ellipsoid, a ConPolyZono");
    check(is_intersecting(F, Polygon(box)) && is_intersecting(cz, F),
          "the whole space meets a polygon, either order");
    check(!is_intersecting(F, Ellipsoid::empty(2)) && !is_intersecting(F, ConZonotope::empty(2)) &&
              !is_intersecting(F, Capsule::empty(2)) && !is_intersecting(F, Interval::empty(2)) &&
              !is_intersecting(F, ZonoBundle::empty(2)),
          "the whole space meets no empty set");
    // a level set: the interval enclosure of the other set (the unit circle)
    const LevelSet circ(test::circle(0, 0, 1), 2, CompOp::eq);
    check(is_intersecting(circ, near) && !is_intersecting(circ, far) &&
              is_intersecting(circ, box) && is_intersecting(poly, circ) &&
              is_intersecting(circ, E) && is_intersecting(circ, cap) && is_intersecting(circ, cz) &&
              is_intersecting(circ, zb) && is_intersecting(circ, pz) &&
              is_intersecting(circ, cpz) &&
              !is_intersecting(circ, Polytope(Interval(test::vec({5, 5}), test::vec({6, 6})))),
          "a level set meets the other set's interval enclosure");
    // a polygon: the polygon of the other set
    const Polygon pg(box);
    const Interval apart(test::vec({5, 5}), test::vec({6, 6}));
    check(is_intersecting(pg, near) && !is_intersecting(pg, far) && is_intersecting(pg, box) &&
              !is_intersecting(pg, apart) && is_intersecting(pg, poly) && is_intersecting(pg, cz) &&
              is_intersecting(pg, zb) && is_intersecting(pg, pz) && is_intersecting(pg, E) &&
              is_intersecting(pg, cap) && is_intersecting(far, pg) == false,
          "a polygon meets the polygon of the other set");
    // a polynomial zonotope and an interval; a constrained zonotope and a bundle
    check(is_intersecting(pz, box) && !is_intersecting(pz, apart) && is_intersecting(box, pz),
          "a polynomial zonotope and an interval");
    check(is_intersecting(cz, zb) && !is_intersecting(cz, ZonoBundle(std::vector<Zonotope>{far})) &&
              is_intersecting(zb, cz),
          "a constrained zonotope and a bundle");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_tolerance_is_checked();
    the_pairs_completed_from_cora();
    return test::finish("cont_set is_intersecting");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
