// test_cont_set_volume - ContSet::volume through the base class, on several classes
//
// The volumes of a box, a parallelogram and a disk in several classes, the empty set, and the
// refused arguments.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Niklas Kochdumper
// CORA: contSet/@contSet/volume.m
// CORA: contSet/@contSet/volume_.m
// PROPERTY: contSet/@contSet/volume.m
// PROPERTY: contSet/@contSet/volume_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <numbers>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A zonotope of the plane with three generators that is not axis-aligned.
Zonotope plane_zonotope() {
    return Zonotope(vec({1.0, -0.5}), Tensor({{1.0, 0.4}, {0.2, 0.7}, {-0.3, 0.5}}));
}

/// A random 2x2 matrix with entries in [0, 1] and 1 added to the diagonal.
Tensor random_matrix(Rng &rng) {
    const std::vector<double> u = rng.uniform(4, 0.0, 1.0);
    return Tensor::from_data({1.0 + u[0], u[1], u[2], 1.0 + u[3]}, Shape{2, 2});
}

/// The value of a scalar tensor.
double scalar(const Tensor &t) { return t.data()[0]; }

/// volume: the box, the parallelogram and the ball have the volumes of their formulas, the same
/// set in other classes has the same volume, the empty set has 0, a class without one refuses.
void volume_of_every_class(const std::string &b) {
    // the box: the product of the widths, as an interval, a zonotope and a polytope
    const Interval box(vec({0.0, -1.0, 2.0}), vec({2.0, 1.0, 5.0}));
    const ContSet &I = box;
    check(std::abs(scalar(I.volume()) - 12.0) < 1e-12, b + ": the interval box");
    const Zonotope Zb(box);
    const ContSet &Z = Zb;
    check(std::abs(scalar(Z.volume()) - 12.0) < 1e-9, b + ": the zonotope of the box");
    const Polytope Pb(box);
    const ContSet &P = Pb;
    check(std::abs(scalar(P.volume()) - 12.0) < 1e-9, b + ": the polytope of the box");
    // a random zonotope of the plane and its polytope have one area
    Rng rng(4);
    for (int i = 0; i < 5; ++i) {
        const Zonotope R = Zonotope(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}))
                               .linear_map(random_matrix(rng));
        const ContSet &RZ = R;
        const Polytope RP(R);
        check(std::abs(scalar(RZ.volume()) - RP.volume()) < 1e-8,
              b + ": a parallelogram in two classes");
    }
    // the ball of radius 2 in the plane
    const Ellipsoid ball(Tensor({{4.0, 0.0}, {0.0, 4.0}}));
    check(std::abs(scalar(ball.volume()) - 4.0 * std::numbers::pi * 1.0) < 1e-9 * 20,
          b + ": the disk");
    // through the base class: the volume of the class itself
    const ContSet &SB = ball;
    check(std::abs(scalar(SB.volume()) - scalar(ball.volume())) < 1e-12,
          b + ": the disk, the base");
    const Capsule cap(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.5);
    const ContSet &SC = cap;
    check(std::abs(scalar(SC.volume()) - scalar(cap.volume())) < 1e-12, b + ": a capsule");
    const ContSet &SF = Fullspace(2);
    check(std::isinf(scalar(SF.volume())), b + ": the whole space");
    const Polygon square(Tensor({{0.0, 0.0}, {2.0, 0.0}, {2.0, 2.0}, {0.0, 2.0}}));
    const ContSet &SP = square;
    check(std::abs(scalar(SP.volume()) - 4.0) < 1e-12, b + ": a square polygon");
    // the empty set and the arguments
    const ContSet &E = EmptySet(2);
    check(scalar(E.volume()) == 0.0, b + ": the empty set");
    check(test::raises([&] { I.volume("approx"); }, Error::wrong_value), b + ": a method");
    check(test::raises([&] { I.volume("exact", 0); }, Error::wrong_value), b + ": an order");
    const ConZonotope cz(plane_zonotope());
    const ContSet &C = cz;
    check(test::raises([&] { C.volume(); }, Error::noops), b + ": a class without a volume");
    check(scalar(ConZonotope::empty(2).volume()) == 0.0, b + ": an empty set has volume 0");
    // with the checks off the class answers: the interval ignores the method
    ChecksScope off(false);
    check(std::abs(scalar(I.volume("approx")) - 12.0) < 1e-12, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { volume_of_every_class(b); });
    return test::finish("cont_set volume");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
