// test_spectra_shadow_convex_hull - the convex hull of the union
//
//   HAND       two intervals: points between them, and the bounds of the hull by multipliers; with
//   a
//              ray, whose directions the other set does not get; with the empty set
//   PROPERTY   random combinations of points of two disks
//   ERROR      a set of another dimension

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/spectra_shadow/spectra_testing.h"
#include "testing.h"

#include <cmath>
#include <limits>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The interval [lo, hi].
SpectraShadow aux_line(double lo, double hi) {
    return SpectraShadow(Interval(vec({lo}), vec({hi})));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // [0, 1] and [2, 3]
    const SpectraShadow low = aux_line(0, 1), high = aux_line(2, 3), S = low.convex_hull(high);
    const std::vector<double> middle = test::hull_variables(low, {1.0}, high, {-1.0}, 0.5);
    check(test::holds(S, middle) && close(test::point(S, middle), {1.5}), "between the sets");
    // 3 - x and x as sums of diagonal entries: the LMIs, the matrices of the cones and the ties
    const double above = test::bound(
        S, {1.0},
        {{22, 3.0}, {16, 3.0}, {3, 3.0}, {10, 3.0}, {17, 1.0}, {1, 0.5}, {5, 2.0}, {8, 0.5}});
    const double below = test::bound(S, {-1.0}, {{15, 1.0}, {0, 0.5}, {7, 0.5}, {12, 2.0}});
    check(close(above, 3.0) && close(below, 0.0), "[0, 3]");
    // the point 0 and the ray x >= 1 in the plane y = 1
    const double inf = std::numeric_limits<double>::infinity();
    const SpectraShadow origin(Zonotope(vec({0.0, 0.0}), Tensor::zeros({0, 2})));
    const SpectraShadow ray(Interval(vec({1.0, 1.0}), vec({inf, 1.0})));
    const SpectraShadow open = origin.convex_hull(ray);
    check(test::holds(open, test::hull_variables(origin, {}, ray, {10.0, 1.0}, 0.5)), "with a ray");
    // the directions of the ray alone, (5, 0), are no points: the weight 0 needs the point 0
    std::vector<double> only = test::hull_variables(origin, {}, ray, {10.0, 1.0}, 1);
    only[4] = 5;
    only[7] = 1e6;
    only[8] = only[10] = 5;
    check(!test::holds(open, only), "no direction of the ray is a point");
    // the empty set adds nothing: only the weight 0
    const SpectraShadow none = SpectraShadow::empty(1), same = none.convex_hull(high);
    check(test::holds(same, test::hull_variables(none, {0.0}, high, {0.5}, 0)) &&
              !test::holds(same, test::hull_variables(none, {0.0}, high, {0.5}, 0.1)),
          "with the empty set");
    // two disks
    const Tensor E({{1.0, 0.0}, {0.0, 1.0}});
    const SpectraShadow left(Ellipsoid(vec({0.0, 0.0}), E)), right(Ellipsoid(vec({4.0, 0.0}), E));
    const SpectraShadow disks = left.convex_hull(right);
    Rng rng(4);
    for (int i = 0; i < 30; ++i) {
        const std::vector<double> r = rng.uniform(3, 0.0, 1.0);
        const std::vector<double> a{std::cos(6 * r[0]), std::sin(6 * r[0])};
        const std::vector<double> b{4 + std::cos(6 * r[1]), std::sin(6 * r[1])};
        const std::vector<double> beta = test::hull_variables(left, a, right, b, r[2]);
        const double x = r[2] * a[0] + (1 - r[2]) * b[0], y = r[2] * a[1] + (1 - r[2]) * b[1];
        check(test::holds(disks, beta) && close(test::point(disks, beta), {x, y}),
              "a combination of two points");
    }
    check(test::raises([&] { disks.convex_hull(aux_line(0, 1)); }, Error::dimension_mismatch),
          "refused: another dimension");
    ChecksScope off(false);
    check(aux_line(0, 1).convex_hull(aux_line(2, 3)).num_generators() == 11,
          "valid with checks off");
    return test::finish("spectra_shadow convex_hull");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
