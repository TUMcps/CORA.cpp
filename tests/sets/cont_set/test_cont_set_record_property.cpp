// test_cont_set_record_property - the texts of random sets hold the data they were built from

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/display.m
// PROPERTY: contSet/@contSet/display.m
// PROPERTY: contSet/@contSet/printSet.m
// PROPERTY: contSet/@contSet/getPrintSetInfo.m
// PROPERTY: matrixSet/@matrixSet/printSet.m
// PROPERTY: contSet/@capsule/display.m
// PROPERTY: contSet/@capsule/getPrintSetInfo.m
// PROPERTY: contSet/@conPolyZono/display.m
// PROPERTY: contSet/@conPolyZono/getPrintSetInfo.m
// PROPERTY: contSet/@conZonotope/display.m
// PROPERTY: contSet/@conZonotope/getPrintSetInfo.m
// PROPERTY: contSet/@ellipsoid/display.m
// PROPERTY: contSet/@ellipsoid/getPrintSetInfo.m
// PROPERTY: contSet/@emptySet/display.m
// PROPERTY: contSet/@emptySet/getPrintSetInfo.m
// PROPERTY: contSet/@fullspace/display.m
// PROPERTY: contSet/@fullspace/getPrintSetInfo.m
// PROPERTY: contSet/@interval/display.m
// PROPERTY: contSet/@interval/getPrintSetInfo.m
// PROPERTY: contSet/@polyZonotope/display.m
// PROPERTY: contSet/@polyZonotope/getPrintSetInfo.m
// PROPERTY: contSet/@polygon/display.m
// PROPERTY: contSet/@polygon/getPrintSetInfo.m
// PROPERTY: contSet/@polytope/display.m
// PROPERTY: contSet/@polytope/getPrintSetInfo.m
// PROPERTY: contSet/@probZonotope/display.m
// PROPERTY: contSet/@taylm/display.m
// PROPERTY: contSet/@zonoBundle/display.m
// PROPERTY: contSet/@zonoBundle/getPrintSetInfo.m
// PROPERTY: contSet/@zonotope/display.m
// PROPERTY: contSet/@zonotope/getPrintSetInfo.m
// PROPERTY: matrixSet/@intervalMatrix/getPrintSetInfo.m
// PROPERTY: matrixSet/@matPolytope/display.m
// PROPERTY: matrixSet/@matPolytope/getPrintSetInfo.m
// PROPERTY: matrixSet/@matZonotope/display.m
// PROPERTY: matrixSet/@matZonotope/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "record_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::record::check_texts;
using test::record::field;
using test::record::random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Zonotopes, intervals, zonotope bundles, capsules and ellipsoids.
void convex_sets(Rng &rng, const std::string &b) {
    const int64_t n = 2 + int64_t(rng.uniform(0.0, 2.0)), q = 2 + int64_t(rng.uniform(0.0, 3.0));
    const Tensor c = random(rng, {n}), G = random(rng, {q, n});
    check_texts(Zonotope(c, G).record(), {field("center", c), field("generators", G)}, "zonotope",
                b + ": zonotope");
    const Tensor sup = c + random(rng, {n}).abs();
    check_texts(Interval(c, sup).record(), {field("inf", c), field("sup", sup)}, "interval",
                b + ": interval");
    // the empty interval and a bundle, whose record nests its zonotopes
    check_texts(Interval::empty(n).record(), {{"n", {double(n)}}}, "", b + ": empty interval");
    const Tensor c2 = random(rng, {n}), G2 = random(rng, {n, n});
    check_texts(ZonoBundle({Zonotope(c, G), Zonotope(c2, G2)}).record(), {}, "zonoBundle",
                b + ": zonoBundle");
    const std::string zb = print(ZonoBundle({Zonotope(c, G), Zonotope(c2, G2)}).record());
    for (const Tensor &t : {c, G, c2, G2}) {
        check(test::record::holds_run(test::record::numbers(zb), t.data()),
              b + ": the bundle's statement holds its zonotopes: " + zb);
    }
    // a capsule and an ellipsoid
    const Tensor g = random(rng, {n});
    const double r = rng.uniform(1.0, 9.0);
    check_texts(Capsule(c, g, r).record(), {field("c", c), field("g", g), {"r", {r}}}, "capsule",
                b + ": capsule");
    // a symmetric positive definite shape matrix
    const Tensor L = random(rng, {n, n});
    const Tensor S = L.matmul(L.matrix_transpose());
    const Tensor Q = (S + S.matrix_transpose()) * 0.5;
    const double tol = rng.uniform(1e-9, 1e-6);
    check_texts(Ellipsoid(c, Q, tol).record(), {field("q", c), field("Q", Q), {"tol", {tol}}},
                "ellipsoid", b + ": ellipsoid");
    // the sets that hold their dimension alone
    check_texts(EmptySet(q + 1).record(), {{"n", {double(q + 1)}}}, "emptySet", b + ": emptySet");
    check_texts(Fullspace(q + 2).record(), {{"n", {double(q + 2)}}}, "fullspace",
                b + ": fullspace");
}

/// Constrained and polynomial zonotopes.
void polynomial_sets(Rng &rng, const std::string &b) {
    const int64_t n = 2 + int64_t(rng.uniform(0.0, 2.0));
    const Tensor c = random(rng, {n}), G = random(rng, {3, n}), GI = random(rng, {2, n});
    const Tensor A = random(rng, {2, 3}), rhs = random(rng, {2});
    check_texts(ConZonotope(c, G, A, rhs).record(),
                {field("c", c), field("G", G), field("A", A), field("b", rhs)}, "conZonotope",
                b + ": conZonotope");
    // the polynomial sets on the same center and generators
    const Exponents E{{1, 0}, {0, 2}, {3, 1}};
    check_texts(PolyZonotope(c, G, GI, E, {5, 9}).record(),
                {field("c", c),
                 field("G", G),
                 field("GI", GI),
                 {"E", {1, 0, 0, 2, 3, 1}, true},
                 {"id", {5, 9}}},
                "polyZonotope", b + ": polyZonotope");
    const Exponents EC{{2, 0}, {0, 1}, {1, 1}};
    check_texts(ConPolyZono(c, G, E, A, rhs, EC, GI, {5, 9}).record(),
                {field("c", c),
                 field("G", G),
                 field("A", A),
                 field("b", rhs),
                 field("GI", GI),
                 {"E", {1, 0, 0, 2, 3, 1}, true},
                 {"EC", {2, 0, 0, 1, 1, 1}, true},
                 {"id", {5, 9}}},
                "conPolyZono", b + ": conPolyZono");
}

/// Polytopes, polygons and the matrix sets.
void polytopes_and_matrix_sets(Rng &rng, const std::string &b) {
    const int64_t n = 2 + int64_t(rng.uniform(0.0, 2.0));
    const Tensor A = random(rng, {4, n}), rhs = random(rng, {4}), Ae = random(rng, {1, n}),
                 be = random(rng, {1}), V = random(rng, {5, n});
    check_texts(Polytope(A, rhs, Ae, be).record(),
                {field("A", A), field("b", rhs), field("Ae", Ae), field("be", be)}, "polytope",
                b + ": polytope");
    check_texts(Polytope(V).record(), {field("V", V)}, "polytope", b + ": polytope of vertices");
    // the corners of a random convex quadrilateral, each in its quadrant
    std::vector<double> corners;
    for (const auto &[x, y] : {std::pair<int, int>{1, 1}, {-1, 1}, {-1, -1}, {1, -1}}) {
        corners.push_back(x * rng.uniform(4.0, 5.0));
        corners.push_back(y * rng.uniform(4.0, 5.0));
    }
    const Polygon P(Tensor::from_data(corners, {4, 2}));
    const Record polygon = P.record();
    const std::string code = print(polygon),
                      block = display(polygon, terminal::Style{0, true, false});
    for (const double x : corners) {
        check(test::record::holds_all(test::record::numbers(code), {x}) &&
                  test::record::holds_all(test::record::numbers(block), {x}),
              b + ": the texts of a polygon hold its corners: " + code);
    }
    check(print(polygon, Format::matlab).find(" = polygon(") != std::string::npos,
          b + ": MATLAB's polygon");
    // matrix sets: a center and generator matrices, vertex matrices, two bounds
    const Tensor C = random(rng, {2, 3}), Gm = random(rng, {2, 2, 3}), W = random(rng, {3, 2, 2});
    check_texts(Zonotope::matrix(C, Gm).record(), {field("center", C), field("generators", Gm)}, "",
                b + ": matZonotope");
    check_texts(Polytope::matrix(W).record(), {field("V", W)}, "", b + ": matPolytope");
    const Tensor sup = C + random(rng, {2, 3}).abs();
    check_texts(Interval::matrix(C, sup).record(), {field("inf", C), field("sup", sup)}, "interval",
                b + ": intervalMatrix");
}

/// The classes that code cannot build: a probabilistic zonotope holds its parts, a Taylor model
/// shows the midpoint and the radius of its range.
void probabilistic_and_taylor(Rng &rng, const std::string &b) {
    const Tensor c = random(rng, {2}), G = random(rng, {3, 2}), g = random(rng, {2, 2});
    const Tensor S = g.matmul(g.matrix_transpose());
    const Tensor Sigma = (S + S.matrix_transpose()) * 0.5;
    const double gamma = rng.uniform(1.0, 3.0);
    const ProbZonotope P = ProbZonotope::from_covariance(Zonotope(c, G), Sigma, gamma);
    check_texts(
        P.record(),
        {field("Z/center", c), field("Z/generators", G), field("Sigma", Sigma), {"gamma", {gamma}}},
        "", b + ": probZonotope");
    const double lo = rng.uniform(1.0, 2.0), hi = lo + rng.uniform(1.0, 2.0);
    const std::string T =
        display(Taylm::from_range(lo, hi, 1, 3).record(), terminal::Style{0, true, false});
    check(test::record::holds_all(test::record::numbers(T), {(lo + hi) / 2, (hi - lo) / 2}),
          b + ": the block of a Taylor model: " + T);
}

/// The text of every class is what operator<< and ContSet::display print.
void the_stream_prints_the_block(Rng &rng, const std::string &b) {
    const Zonotope Z(random(rng, {2}), random(rng, {3, 2}));
    const ContSet &S = Z;
    std::ostringstream out;
    out << S;
    check(out.str() == S.display() &&
              test::record::holds_all(test::record::numbers(out.str()), Z.center().data()) &&
              test::record::holds_all(test::record::numbers(out.str()), Z.generators().data()),
          b + ": ContSet::display shows the set: " + out.str());
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(11);
        for (int k = 0; k < 5; ++k) {
            convex_sets(rng, b);
            polynomial_sets(rng, b);
            polytopes_and_matrix_sets(rng, b);
            probabilistic_and_taylor(rng, b);
            the_stream_prints_the_block(rng, b);
        }
    });
    return test::finish("cont_set record property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
