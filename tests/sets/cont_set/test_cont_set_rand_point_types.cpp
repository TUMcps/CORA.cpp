// test_cont_set_rand_point_types - the extreme points of every set, some or all of them

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff, Tobias Ladner
// CORA: contSet/@contSet/randPoint.m
// CORA: contSet/@interval/randPoint_.m
// CORA: contSet/@polygon/randPoint_.m
// CORA: contSet/@polyZonotope/randPoint_.m
// CORA: contSet/@fullspace/randPoint_.m
// CORA: contSet/@emptySet/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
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
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <set>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows of P (N, n), each once.
std::set<std::vector<double>> rows_of(const Tensor &P) {
    const std::vector<double> p = P.data();
    const auto n = std::size_t(P.size(-1));
    std::set<std::vector<double>> rows;
    for (std::size_t k = 0; k < p.size(); k += n) {
        rows.insert({p.begin() + std::ptrdiff_t(k), p.begin() + std::ptrdiff_t(k + n)});
    }
    return rows;
}

/// An interval: different vertices while there are enough, then all of them and facet points; a
/// side without width stays (CORA fails there with 'all'), and a batch shares the ends.
void intervals(const std::string &b) {
    Rng rng(1);
    const Interval box(vec({0.0, -1.0, 5.0}), vec({2.0, 1.0, 5.0}));
    const std::set<std::vector<double>> corners = {
        {0.0, -1.0, 5.0}, {0.0, 1.0, 5.0}, {2.0, -1.0, 5.0}, {2.0, 1.0, 5.0}};
    check(rows_of(box.rand_point("all")) == corners, b + ": all vertices of a flat box");
    check(rows_of(box.rand_point(4, "extreme", rng)) == corners, b + ": four are all");
    check(rows_of(box.rand_point(3, "extreme", rng)).size() == 3, b + ": three differ");
    const std::set<std::vector<double>> many = rows_of(box.rand_point(20, "extreme", rng));
    int seen = 0;
    for (const std::vector<double> &x : many) {
        seen += int(corners.count(x));
        check((x[0] == 0 || x[0] == 2 || std::abs(x[1]) == 1) && x[2] == 5 && x[0] >= 0 &&
                  x[0] <= 2 && std::abs(x[1]) <= 1,
              b + ": a point of the boundary");
    }
    check(seen == 4 && many.size() == 20, b + ": the vertices first, then the facets");
    // 2^12 vertices: distinct ones without listing them all
    const Interval cube(Tensor::zeros({12}), Tensor::ones({12}));
    check(rows_of(cube.rand_point(50, "extreme", rng)).size() == 50, b + ": 50 of 4096 differ");
    check(rows_of(Interval(vec({3.0}), vec({3.0})).rand_point(4, "extreme", rng)).size() == 1,
          b + ": a point");
    const Interval two =
        Interval(Tensor({{0.0, 0.0}, {5.0, 5.0}}), Tensor({{1.0, 1.0}, {6.0, 7.0}}));
    const Tensor P = two.rand_point(4, "extreme", rng);
    check(P.shape() == Shape{2, 4, 2} && two.contains(P.slice(1, 0, 1).squeeze(1)).all(),
          b + ": a batch");
}

/// A polygon: its vertices, then points of its edges; all in the polygon, also for two regions,
/// where CORA fails.
void polygons() {
    Rng rng(2);
    const double nan = std::nan("");
    const Polygon triangle(Tensor({{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}}));
    const std::set<std::vector<double>> corners = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}};
    // CORA drops the vertex (1, 0)
    check(rows_of(triangle.rand_point("all")) == corners, "polygon: all vertices of a triangle");
    check(rows_of(triangle.rand_point(3, "extreme", rng)) == corners, "polygon: three of them");
    // many points lie on the edges
    bool closing = false;
    for (const std::vector<double> &x : rows_of(triangle.rand_point(60, "extreme", rng))) {
        const bool diagonal = std::abs(x[0] + x[1] - 1) < 1e-12;
        check(x[0] == 0 || x[1] == 0 || diagonal, "polygon: a point of an edge");
        closing = closing || (x[0] == 0 && x[1] > 0 && x[1] < 1);
    }
    check(closing, "polygon: the closing edge too");
    // two regions
    const Polygon squares(Tensor({{0.0, 0.0},
                                  {1.0, 0.0},
                                  {1.0, 1.0},
                                  {0.0, 1.0},
                                  {nan, nan},
                                  {5.0, 0.0},
                                  {6.0, 0.0},
                                  {6.0, 1.0},
                                  {5.0, 1.0}}));
    check(rows_of(squares.rand_point("all")).size() == 8, "polygon: two regions, all vertices");
    for (const std::vector<double> &x : rows_of(squares.rand_point(100, "extreme", rng))) {
        const double u = x[0] >= 5 ? x[0] - 5 : x[0];
        check(u >= 0 && u <= 1 && (u == 0 || u == 1 || x[1] == 0 || x[1] == 1),
              "polygon: two regions, on the edges");
    }
    check(test::raises([&] { Polygon::empty().rand_point(3, "extreme", rng); }, Error::empty_set),
          "polygon: the empty one has none");
    check(Polygon::empty().rand_point("all").shape() == Shape{0, 2}, "polygon: empty, all");
}

/// A polynomial zonotope: the images of the corners of the factor box, as CORA gives them for
/// {(a, b^2) + (c / 2, 0)}; its set has further boundary points.
void polynomial_zonotopes(const std::string &b) {
    Rng rng(3);
    const PolyZonotope S(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor({{0.5, 0.0}}),
                         {{1, 0}, {0, 2}}, {1, 2});
    const std::set<std::vector<double>> images = {{-1.5, 1.0}, {-0.5, 1.0}, {0.5, 1.0}, {1.5, 1.0}};
    const Tensor all = S.rand_point("all");
    check(all.shape() == Shape{8, 2} && rows_of(all) == images, b + ": all eight corners");
    check(rows_of(S.rand_point(8, "extreme", rng)) == images, b + ": eight of eight");
    check(rows_of(S.rand_point(3, "extreme", rng)).size() <= 3, b + ": three");
    const PolyZonotope point(vec({1.0, 2.0}), Tensor::zeros({0, 2}), Tensor::zeros({0, 2}), {}, {});
    check(test::close(point.rand_point(2, "extreme", rng), {1.0, 2.0, 1.0, 2.0}, 0),
          b + ": a point");
}

/// Every class with an "all" lists the vertices of the box; extreme points attain a support value.
void the_other_classes(const std::string &b) {
    Rng rng(4);
    const Interval box(vec({0.0, -1.0}), vec({2.0, 1.0}));
    const Zonotope Z(box);
    const std::set<std::vector<double>> corners = {
        {0.0, -1.0}, {0.0, 1.0}, {2.0, -1.0}, {2.0, 1.0}};
    for (const Set &S :
         std::vector<Set>{box, Z, Polytope(box), ConZonotope(Z), ZonoBundle({Z, Z})}) {
        check(rows_of(S->rand_point("all")) == corners, b + ": all of " + S.class_name());
        for (const std::vector<double> &x : rows_of(S->rand_point(12, "extreme", rng))) {
            check(std::abs(x[0] - 1) >= 1 - 1e-9 || std::abs(x[1]) >= 1 - 1e-9,
                  b + ": on the boundary: " + S.class_name());
        }
    }
    const Ellipsoid E(Tensor::eye(2));
    const Capsule C(vec({0.0, 0.0}), vec({1.0, 0.0}), 1.0);
    for (const ContSet *S : std::vector<const ContSet *>{&E, &C}) {
        check(S->rand_point(5, "extreme", rng).shape() == Shape{5, 2}, b + ": " + S->class_name());
        check(test::raises([&] { (void)S->rand_point("all"); }, Error::not_supported, "all"),
              b + ": not all of " + S->class_name());
    }
}

/// The whole space has a coordinate at an infinite end, the empty set no point.
void special_sets() {
    Rng rng(5);
    const Tensor P = Fullspace(3).rand_point(30, "extreme", rng);
    for (const std::vector<double> &x : rows_of(P)) {
        check(int(std::isinf(x[0])) + int(std::isinf(x[1])) + int(std::isinf(x[2])) == 1,
              "fullspace: one infinite coordinate");
    }
    check(rows_of(Fullspace(2).rand_point("all")).size() == 4, "fullspace: 2^n corners");
    check(EmptySet(2).rand_point(4, "extreme", rng).shape() == Shape{0, 2} &&
              EmptySet(2).rand_point("all").size(0) == 0,
          "empty: no point");
}

/// The default type is "standard", also by name; the generator is optional; other types, another
/// count than "all" and "all" of the standard points are refused.
void types_and_refusals() {
    const Polygon L(Tensor({{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}}));
    Rng fresh(kSeed);
    check(test::close(L.rand_point(4, "standard"), L.rand_point(4), 0), "standard");
    check(test::close(L.rand_point(4, "extreme"), L.rand_point(4, "extreme", fresh), 0),
          "a fresh generator");
    check(
        test::raises([&] { (void)L.rand_point(4, "gaussian"); }, Error::not_supported, "gaussian"),
        "gaussian");
    check(test::raises([&] { (void)L.rand_point("some"); }, Error::wrong_value), "some");
    check(test::raises([&] { (void)L.rand_point("all", "standard"); }, Error::wrong_value),
          "all standard");
    check(test::raises([&] { (void)L.rand_point(-1, "extreme"); }, Error::wrong_value), "-1");
    ChecksScope off(false);
    check(L.rand_point("all").size(0) == 3, "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        intervals(b);
        polynomial_zonotopes(b);
        the_other_classes(b);
    });
    polygons();
    special_sets();
    types_and_refusals();
    return test::finish("cont_set rand_point types");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
