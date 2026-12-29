// test_lean_polytope - the operations of Polytope that the CORALean oracle serves
//
// Bit for bit where CORALean builds the same set: Inf, empty, and and cartProd of halfspace
// polytopes (their rows stack), interval, box and center of vertices (the extremes, and the
// mean as an interval that is a point at nearest), contains (a Boolean), the polytope of an
// interval, and the vertices that convHull and enclosePoints keep (CORALean lists every point,
// CORA.cpp the extreme ones: compared after compact 'V').

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// ORACLE: contSet/@polytope/Inf.m
// ORACLE: contSet/@polytope/empty.m
// ORACLE: contSet/@polytope/and_.m
// ORACLE: contSet/@polytope/cartProd_.m
// ORACLE: contSet/@polytope/private/priv_cartProd.m
// ORACLE: contSet/@polytope/box.m
// ORACLE: contSet/@polytope/center.m
// ORACLE: contSet/@polytope/interval.m
// ORACLE: contSet/@polytope/contains_.m
// ORACLE: contSet/@polytope/convHull_.m
// ORACLE: contSet/@polytope/enclose.m
// ORACLE: contSet/@polytope/enclosePoints.m
// ORACLE: contSet/@polytope/reduceOverDomain.m
// ORACLE: contSet/@interval/polytope.m
// ORACLE: contSet/@contSet/Inf.m
// ORACLE: contSet/@contSet/cartProd.m
// ORACLE: contSet/@contSet/cartProd_.m
// ORACLE: contSet/@contSet/convHull.m
// ORACLE: contSet/@contSet/convHull_.m
// ORACLE: contSet/@contSet/empty.m
// ORACLE: contSet/@contSet/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// k points of n dimensions on a sphere of the given radius about a center: all extreme.
Tensor aux_sphere(oracle::Random &rnd, int64_t n, int64_t k, double radius = 1.0,
                  double shift = 0.0) {
    std::vector<double> x = rnd.matrix(n, k).data();
    for (int64_t c = 0; c < k; ++c) {
        double norm = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            norm += x[i * k + c] * x[i * k + c];
        }
        for (int64_t i = 0; i < n; ++i) {
            x[i * k + c] = shift + radius * x[i * k + c] / std::sqrt(norm);
        }
    }
    // the draws are CORA's columns (n, k); the vertices are their columns, one per row
    return Tensor::from_data(x, {n, k}).matrix_transpose();
}

/// The box |x| <= 2 and m random rows with offset 3: nonempty and bounded.
Polytope aux_halfspaces(oracle::Random &rnd, int64_t n, int64_t m) {
    // the negative identity with +0 off the diagonal, as the oracle prints it
    const Tensor eye = Tensor::eye(n), negative = eye * 0.0 - eye;
    return {Tensor::concat({eye, negative, rnd.matrix(m, n)}, 0),
            Tensor::concat({Tensor::ones({2 * n}) * 2.0, Tensor::ones({m}) * 3.0}, 0)};
}

/// The vertices of a result, reduced to the extreme ones as CORA.cpp keeps them.
Polytope aux_extreme(const Polytope &P) { return P.compact("V"); }

/// An answer with a nonempty error interval is not a polytope of doubles: gather refuses it, and
/// takes the same answer without the error. The answer is made by hand, no oracle is asked.
void aux_inexact_answer() {
    const Polytope P(Tensor({{1.0, 0.0}, {0.0, 1.0}}), test::vec({1.0, 2.0}));
    const lean::Polytope sent(P);
    cora::Json answer = sent.to_json();
    const std::string &dtype = sent.dtype();
    const Polytope back = lean::Polytope::from_json(dtype, answer).gather();
    test::check(test::close(back.A(), P.A(), 0) && test::close(back.b(), P.b(), 0),
                "gather: an exact answer");
    answer.set("E", lean::Interval(Interval(test::vec({0.0}), test::vec({1.0}))).to_json());
    test::check(!lean::Polytope::from_json(dtype, answer).exact(), "an answer with an error");
    test::check(test::raises([&] { lean::Polytope::from_json(dtype, answer).gather(); },
                             Error::wrong_value, "Polytope.gather: the oracle's polytope"),
                "gather: a nonempty error interval");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    aux_inexact_answer();
    if (!oracle::available()) {
        return test::finish("lean polytope");
    }
    oracle::run("polytope.Inf",
                [](oracle::Random &) { oracle::check(Polytope::inf(3), lean::Polytope::inf(3)); });
    oracle::run("polytope.empty", [](oracle::Random &) {
        const Polytope mine = Polytope::empty(3);
        // CORALean's empty set is the halfspace 0 <= -1, as CORA.cpp's rows
        oracle::check(Polytope(mine.A(), mine.b()), lean::Polytope::empty(3));
    });
    // one halfspace for all rows over a box, in both types
    oracle::run("polytope.reduceOverDomain", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 4}) {
            const Tensor A = Tensor::concat({rnd.matrix(n + 3, n), Tensor::zeros({1, n})}, 0);
            const Polytope P(A, rnd.matrix(n + 4, 1).squeeze(-1));
            const Tensor lower = rnd.point(n) - 1.0;
            const Interval dom(lower, lower + rnd.point(n).abs());
            for (const char *type : {"outer", "inner"}) {
                oracle::check(P.reduce_over_domain(dom, type),
                              lean::Polytope(P).reduce_over_domain(lean::Interval(dom), type));
            }
        }
    });
    // the intersection of halfspace polytopes stacks their rows
    oracle::run("polytope.and", [](oracle::Random &rnd) {
        const Polytope a = aux_halfspaces(rnd, 3, 2), b = aux_halfspaces(rnd, 3, 3);
        oracle::check(a.intersect(b), lean::Polytope(a).intersect(b));
    });
    oracle::run("polytope.cartProd", [](oracle::Random &rnd) {
        const Polytope a = aux_halfspaces(rnd, 3, 2), b = aux_halfspaces(rnd, 2, 1);
        oracle::check(a.cart_prod(b), lean::Polytope(a).cart_prod(b));
    });
    oracle::run("polytope.interval", [](oracle::Random &rnd) {
        const Polytope P(aux_sphere(rnd, 3, 7));
        oracle::check(P.interval(), lean::Polytope(P).interval());
    });
    oracle::run("polytope.box", [](oracle::Random &rnd) {
        const Polytope P(aux_sphere(rnd, 3, 7));
        const Interval box = P.box().interval();
        oracle::check(box, lean::Polytope(P).interval());
    });
    oracle::run("polytope.center", [](oracle::Random &rnd) {
        const Polytope P(aux_sphere(rnd, 3, 7));
        // the mean of the vertices is the oracle's interval at nearest, a point
        const Tensor mean = P.center("avg");
        const lean::Interval theirs = lean::Polytope(P).center();
        oracle::check(mean, theirs);
    });
    // an interval and a zonotope inside and outside
    oracle::run("polytope.contains", [](oracle::Random &rnd) {
        const Polytope P = aux_halfspaces(rnd, 3, 2);
        const Tensor c = rnd.point(3) * 0.0;
        const Interval inside(c - 0.1, c + 0.1), outside(c - 5.0, c + 5.0);
        oracle::check(P.contains(inside), lean::Polytope(P).contains(inside));
        oracle::check(P.contains(outside), lean::Polytope(P).contains(outside));
        const Zonotope near(c, rnd.matrix(3, 4).matrix_transpose() * 0.05),
            far(c, rnd.matrix(3, 4).matrix_transpose() * 5.0);
        oracle::check(P.contains(near), lean::Polytope(P).contains(near));
        // hulls
        oracle::check(P.contains(far), lean::Polytope(P).contains(far));
        // the empty polytope holds no box but the empty one, which every polytope holds
        const Polytope none = Polytope::empty(3);
        const Interval empty = Interval::empty(3);
        oracle::check(none.contains(inside), lean::Polytope(none).contains(inside));
        oracle::check(P.contains(empty), lean::Polytope(P).contains(empty));
        // a box 2^-30 beyond a face: within tol as the oracle's widened offsets
        const Polytope cube = aux_halfspaces(rnd, 3, 0);
        const Polytope wide(cube.A(), cube.b() + 0x1p-20);
        const Interval over(c - 0.1, test::vec({2.0 + 0x1p-30, 0.1, 0.1}));
        oracle::check(cube.contains(over), lean::Polytope(cube).contains(over));
        oracle::check(cube.contains(over, "exact", 0x1p-20), lean::Polytope(wide).contains(over));
        test::check(lean::Polytope(wide).contains(over),
                    "contains: the box is within the tolerance");
    });
    // points of the halfspace form, on a face of the box and one double to either side: exact
    oracle::run("polytope.containsPoint", [](oracle::Random &rnd) {
        const Polytope P = aux_halfspaces(rnd, 3, 2);
        for (const double x : {0.0, 2.0, std::nextafter(2.0, 3.0), std::nextafter(2.0, 1.0), 5.0}) {
            const Tensor point = test::vec({x, 0.0, 0.0});
            oracle::check(P.contains(point).all(),
                          lean::Polytope(P).contains_point(point.expand_dims(-1)));
        }
    });
    // within a tol, a distance or rounding, as the oracle's widened offsets; off an equality out
    oracle::run("polytope.containsPoint", [](oracle::Random &rnd) {
        const Polytope cube = aux_halfspaces(rnd, 3, 0);
        for (const double tol : {0x1p-20, 0x1p-46}) {
            const Polytope wide(cube.A(), cube.b() + tol);
            for (const double share : {0.5, 1.125}) {
                const Tensor point = test::vec({2.0 + share * tol, 0.0, 0.0});
                oracle::check(cube.contains(point, "exact", tol).all(),
                              lean::Polytope(wide).contains_point(point.expand_dims(-1)));
            }
        }
        const Polytope plane(cube.A(), cube.b(), Tensor({{1.0, 0.0, 0.0}}), test::vec({1.0}));
        for (const double x : {0.5, 1.5}) {
            const Tensor point = test::vec({x, 0.0, 0.0});
            for (const double tol : {0x1p-20, 0x1p-46}) {
                oracle::check(plane.contains(point, "exact", tol).all(),
                              lean::Polytope(plane).contains_point(point.expand_dims(-1)));
            }
        }
    });
    // points of a V-polytope as the oracle's halfspaces of the same segment and triangle
    oracle::run("polytope.containsPoint", [](oracle::Random &) {
        const Polytope segment(Tensor::from_data({0.0, 1.0}, {2, 1}));
        const Polytope unit(Tensor({{1.0}, {-1.0}}), test::vec({1.0, 0.0}));
        for (const double x : {0.5, 1.0 + 0x1p-33}) {
            const Tensor point = test::vec({x});
            oracle::check(segment.contains(point).all(),
                          lean::Polytope(unit).contains_point(point.expand_dims(-1)));
        }
        const Polytope triangle(Tensor::from_data({0.0, 0.0, 1.0, 0.0, 0.0, 1.0}, {3, 2}));
        const Polytope rows(Tensor({{-1.0, 0.0}, {0.0, -1.0}, {1.0, 1.0}}),
                            test::vec({0.0, 0.0, 1.0}));
        for (const double x : {0.25, 2.0}) {
            const Tensor point = test::vec({x, x});
            oracle::check(triangle.contains(point).all(),
                          lean::Polytope(rows).contains_point(point.expand_dims(-1)));
        }
    });
    // no bounded polytope holds R^n; the oracle is asked about a box far beyond this one
    oracle::run("polytope.contains", [](oracle::Random &rnd) {
        const Polytope cube = aux_halfspaces(rnd, 3, 0);
        const Interval far(Tensor::ones({3}) * -0x1p100, Tensor::ones({3}) * 0x1p100);
        oracle::check(cube.contains(Fullspace(3)), lean::Polytope(cube).contains(far));
    });
    oracle::run("polytope.convHull", [](oracle::Random &rnd) {
        const Polytope a(aux_sphere(rnd, 3, 5)), b(aux_sphere(rnd, 3, 5, 0.5, 1.0));
        const Polytope theirs = lean::Polytope(a).convex_hull(b).gather();
        test::check(
            oracle::agree("convHull", a.convex_hull(b), lean::Polytope(aux_extreme(theirs))),
            "convHull: the extreme vertices of the oracle's list");
        test::check(oracle::agree("enclose", a.enclose(b), lean::Polytope(aux_extreme(theirs))),
                    "enclose: the same hull");
    });
    // the hull of points: CORALean lists them all, CORA.cpp the extreme ones
    oracle::run("polytope.enclosePoints", [](oracle::Random &rnd) {
        const Tensor points = aux_sphere(rnd, 3, 9);
        const Polytope theirs = lean::Polytope::enclose_points(points.matrix_transpose()).gather();
        test::check(oracle::agree("enclosePoints", Polytope::enclose_points(points),
                                  lean::Polytope(aux_extreme(theirs))),
                    "enclosePoints: the extreme points of the oracle's list");
    });
    oracle::run("interval.polytope", [](oracle::Random &rnd) {
        const Interval I = rnd.box(3);
        oracle::check(Polytope(I), lean::Polytope::from_interval(I));
    });
    return test::finish("lean polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
