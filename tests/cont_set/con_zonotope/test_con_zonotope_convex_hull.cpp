// test_con_zonotope_convex_hull - ConZonotope::convex_hull: the exact hull with other sets

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@conZonotope/convHull_.m
// PROPERTY: contSet/@conZonotope/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_zonotope_testing.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/registry.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: the hull of [0, 1] and [2, 3] is [0, 3], by both methods; a point, an interval, a
/// zonotope.
void convex_hull_known(const std::string &b) {
    const ConZonotope A(vec({0.5}), Tensor({{0.5}}));
    const ConZonotope B(vec({2.5}), Tensor({{0.5}}));
    for (const char *method : {"exact", "exact:Raghuraman", "exact:Kochdumper"}) {
        const ConZonotope H = A.convex_hull(B, method);
        check(close(H.interval().inf(), {0}, 1e-9) && close(H.interval().sup(), {3}, 1e-9),
              b + ": the hull [0, 3] (" + method + ")");
    }
    const ConZonotope R = A.convex_hull(B);
    check(close(R.c().expand_dims(-1), {1.5}, 0) &&
              close(R.generators().matrix_transpose(), {0.5, 0.5, -1, 0, 0, 0, 0}, 0),
          b + ": the center is the mean, the generators of both, (c-c2)/2, and the slacks");
    check(R.A().shape() == Shape{4, 7} && R.b().shape() == Shape{4},
          b + ": 2 (m1 + m2) slack rows");
    check(close(R.b(), {-0.5, -0.5, -0.5, -0.5}, 0), b + ": the offsets -1/2");
    check(close(A.convex_hull(test::vec({5.0})).interval().sup(), {5}, 1e-9), b + ": a point");
    check(close(A.convex_hull(Interval(vec({-2.0}), vec({-1.0}))).interval().inf(), {-2}, 1e-9),
          b + ": an interval");
    // hull with a zonotope
    check(close(A.convex_hull(Zonotope(test::vec({3.0}), Tensor({{1.0}}))).interval().sup(), {4},
                1e-9),
          b + ": a zonotope");
    // constraints of both sets are kept: the segment x1 + x2 = 1 and the origin give a triangle
    const ConZonotope segment(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}),
                              Tensor({{1.0, 1.0}}), vec({1.0}));
    const ConZonotope T = segment.convex_hull(vec({0.0, 0.0}));
    check(close(T.interval().inf(), {0, 0}, 1e-9) && close(T.interval().sup(), {1, 1}, 1e-9),
          b + ": the triangle (0,0), (0,1), (1,0)");
    check(T.contains(vec({0.3, 0.3})) && !T.contains(vec({0.7, 0.7})), b + ": inside and outside");
    const Set via_set = convex_hull(A, Set(B));
    check(via_set.is<ConZonotope>(), b + ": through the registry");
}

/// The hull of a list contains this set and every member (CORA's list form leaves the first out).
void convex_hull_of_a_list(const std::string &b) {
    const ConZonotope A(vec({0.0}), Tensor({{0.5}})), B(vec({3.0}), Tensor({{0.5}})),
        C(vec({-4.0}), Tensor({{0.5}}));
    const ConZonotope H = A.convex_hull(std::vector<ConZonotope>{B, C});
    check(close(H.interval().inf(), {-4.5}, 1e-9) && close(H.interval().sup(), {3.5}, 1e-9),
          b + ": the list: all three sets, the first included");
    check(A.convex_hull(std::vector<ConZonotope>{B}).contains(vec({1.5})),
          b + ": one other: the segment");
}

/// Stated property: both methods give the same set, and the hull holds the points of both sets.
void convex_hull_property(const std::string &b) {
    cora::Rng rng(29);
    for (int k = 0; k < 3; ++k) {
        const ConZonotope A = test::random_con_zonotope(rng, 2, 3, 1),
                          B = test::random_con_zonotope(rng, 2, 3, 1);
        const ConZonotope R = A.convex_hull(B), K = A.convex_hull(B, "exact:Kochdumper");
        const Tensor pa = test::sample_points(A, rng, 15), pb = test::sample_points(B, rng, 15);
        const Tensor ra = pa.matrix_transpose(), rb = pb.matrix_transpose();
        check(R.contains(ra, "exact", 1e-7).all() && R.contains(rb, "exact", 1e-7).all(),
              b + ": Raghuraman holds both");
        check(K.contains(ra, "exact", 1e-7).all() && K.contains(rb, "exact", 1e-7).all(),
              b + ": Kochdumper holds both");
        // a midpoint of two points is in the hull, and the two methods have the same interval
        check(R.contains((ra + rb) * 0.5, "exact", 1e-7).all(), b + ": midpoints are in the hull");
        check(close(R.interval().inf(), K.interval().inf(), 1e-7) &&
                  close(R.interval().sup(), K.interval().sup(), 1e-7),
              b + ": the same interval by both methods");
    }
}

/// Wrong operands and methods are refused; with the checks off the result is the same.
void checks_and_their_switch() {
    const ConZonotope A(vec({0.5}), Tensor({{0.5}}));
    check(test::raises([&] { A.convex_hull(ConZonotope(vec({1.0, 2.0}), Tensor({{1.0, 1.0}}))); },
                       Error::dimension_mismatch),
          "convex_hull: different dimensions");
    check(test::raises([&] { A.convex_hull(A, "outer"); }, Error::wrong_value),
          "convex_hull: a method");
    check(test::raises([&] { A.convex_hull(vec({1.0, 2.0})); }, Error::dimension_mismatch),
          "convex_hull: a point is a column");
    check(test::raises(
              [&] {
                  A.convex_hull(
                      std::vector<ConZonotope>{ConZonotope(vec({1.0, 2.0}), Tensor({{1.0, 1.0}}))});
              },
              Error::dimension_mismatch),
          "convex_hull: a list of other dimensions");
    const Tensor on = A.convex_hull(A).A();
    ChecksScope off(false);
    // the same with the checks off
    check(close(A.convex_hull(A).A(), on, 0), "convex_hull: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        convex_hull_known(b);
        convex_hull_of_a_list(b);
        convex_hull_property(b);
    });
    checks_and_their_switch();
    return test::finish("con_zonotope convex_hull");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
