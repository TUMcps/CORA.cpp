// test_cont_set_constructors_property - the constructors and accessors of the sets on random data
//
// What a constructor builds is what the definition of its class says: the points c + G' b lie in
// the zonotope and in the constrained zonotope with A b = rhs, the points between the bounds in the
// interval, the common points in the bundle, the constant and the range in the Taylor model, the
// points that satisfy every constraint in the level set and the vertex matrices in the matrix
// polytope. The base class reports the class, the dimension and the empty members; the table of
// binary operations gives one result in either order; the empty object of a polytope answers as
// R^n in halfspace form and as the empty set in vertex form. Wrong sizes are refused.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@contSet/contSet.m
// CORA: contSet/@contSet/reorder.m
// CORA: contSet/@contSet/representsa_emptyObject.m
// CORA: contSet/@zonotope/zonotope.m
// CORA: contSet/@zonotope/generators.m
// CORA: contSet/@interval/interval.m
// CORA: contSet/@conZonotope/conZonotope.m
// CORA: contSet/@conZonotope/generators.m
// CORA: contSet/@zonoBundle/zonoBundle.m
// CORA: contSet/@taylm/taylm.m
// CORA: contSet/@taylm/dim.m
// CORA: contSet/@levelSet/levelSet.m
// CORA: contSet/@polytope/isemptyobject.m
// CORA: matrixSet/@matPolytope/matPolytope.m
// CORA: matrixSet/@matPolytope/isempty.m
// PROPERTY: contSet/@contSet/contSet.m
// PROPERTY: contSet/@contSet/reorder.m
// PROPERTY: contSet/@contSet/representsa_emptyObject.m
// PROPERTY: contSet/@zonotope/zonotope.m
// PROPERTY: contSet/@zonotope/generators.m
// PROPERTY: contSet/@interval/interval.m
// PROPERTY: contSet/@conZonotope/conZonotope.m
// PROPERTY: contSet/@conZonotope/generators.m
// PROPERTY: contSet/@zonoBundle/zonoBundle.m
// PROPERTY: contSet/@taylm/taylm.m
// PROPERTY: contSet/@taylm/dim.m
// PROPERTY: contSet/@levelSet/levelSet.m
// PROPERTY: contSet/@polytope/isemptyobject.m
// PROPERTY: matrixSet/@matPolytope/matPolytope.m
// PROPERTY: matrixSet/@matPolytope/isempty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;
using test::check;
using test::close;
using test::raises;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vector = std::vector<double>;

/// The dimension of the trial t: 1 to 4.
int64_t dim_of(int t) { return 1 + t % 4; }

double dot(const Vector &a, const Vector &b) {
    double sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

/// c + sum_i b_i G_i with the generators as rows of G (h x n).
Vector point_of(const Vector &c, const Vector &G, const Vector &b) {
    Vector p = c;
    for (std::size_t i = 0; i < b.size(); ++i) {
        for (std::size_t j = 0; j < c.size(); ++j) {
            p[j] += b[i] * G[i * c.size() + j];
        }
    }
    return p;
}

/// The support d'c + sum_i |d'G_i| of a zonotope, computed from its data.
double zonotope_support(const Vector &c, const Vector &G, const Vector &d) {
    double value = dot(d, c);
    for (std::size_t i = 0; i * c.size() < G.size(); ++i) {
        const auto row = G.begin() + std::ptrdiff_t(i * c.size());
        value += std::abs(dot(d, Vector(row, row + std::ptrdiff_t(c.size()))));
    }
    return value;
}

/// The zonotope {c + G' b} holds its points, has the support of its data and refuses other sizes.
void zonotopes_hold_their_points() {
    Rng rng(101);
    for (int t = 0; t < 12; ++t) {
        const int64_t n = dim_of(t), h = t % 5;
        const Vector c = rng.uniform(std::size_t(n), -2, 2);
        const Vector G = rng.uniform(std::size_t(n * h), -1, 1);
        const Zonotope Z(vec(c), Tensor::from_data(G, {h, n}));
        check(Z.dim() == n && Z.nr_generators() == h && Z.generators().shape() == Shape{h, n},
              "zonotope: the dimension and the number of generators");
        // one generator per row: every row of the accessor is a generator of the set
        const Vector rows = Z.generators().data();
        for (int k = 0; k < 4; ++k) {
            const Vector d = rng.normal(std::size_t(n), 1.0);
            const double h_d = Z.support_function(vec(d)).item();
            check(close(h_d, zonotope_support(c, rows, d)) && close(h_d, zonotope_support(c, G, d)),
                  "zonotope: the support of c + G' b");
            const Vector p = point_of(c, G, rng.uniform(std::size_t(h), -1, 1));
            check(dot(d, p) <= h_d + 1e-12, "zonotope: a point is below the support");
            if (h > 0) {
                // flat sets (h < n) need a tolerance
                check(Z.contains(vec(p), "exact", 1e-8).all(), "zonotope: c + G' b lies in it");
            }
        }
    }
    // a batch: member k has the data k
    const Zonotope Z(Tensor::from_data({0, 0, 1, 1}, {2, 2}),
                     Tensor::from_data({1, 0, 2, 0}, {2, 1, 2}));
    check(close(Z.support_function(vec({1, 0})), Vector{1, 3}), "zonotope: a batch");
    // wrong sizes, and matrix generators
    check(raises([] { Zonotope(vec({0, 0}), Tensor::from_data({1, 1, 1}, {1, 3})); },
                 Error::wrong_input_in_constructor),
          "zonotope: generators of another dimension are refused");
    const Zonotope M = Zonotope::matrix(Tensor::eye(2), Tensor::zeros({3, 2, 2}));
    check(M.elem_rank() == 2 && M.nr_generators() == 3, "zonotope: a matrix zonotope");
    check(raises([] { Zonotope::matrix(Tensor::eye(2), Tensor::zeros({3, 2})); },
                 Error::wrong_input_in_constructor),
          "zonotope: matrix generators without the element axes are refused");
}

/// The interval holds the points between its bounds and no other; unordered bounds are refused.
void intervals_are_their_bounds() {
    Rng rng(102);
    for (int t = 0; t < 12; ++t) {
        const int64_t n = dim_of(t);
        const Vector lo = rng.uniform(std::size_t(n), -2, 0),
                     width = rng.uniform(std::size_t(n), 0.1, 2);
        Vector hi = lo, inside = lo, outside = lo;
        for (std::size_t i = 0; i < lo.size(); ++i) {
            hi[i] = lo[i] + width[i];
            inside[i] = outside[i] = lo[i] + rng.uniform(0, 1) * width[i];
        }
        outside[std::size_t(t) % lo.size()] = hi[std::size_t(t) % lo.size()] + 0.01;
        // inside the bounds, outside them, and the bounds the wrong way round
        const Interval I(vec(lo), vec(hi));
        check(I.dim() == n && I.contains(vec(inside), "exact").all() &&
                  !I.contains(vec(outside), "exact").all(),
              "interval: the points between the bounds");
        check(close(I.support_function(Tensor::ones({n})).item(), dot(hi, Vector(hi.size(), 1))),
              "interval: the upper bound is the support");
        check(raises([&] { Interval(vec(hi), vec(lo)); }, Error::wrong_input_in_constructor),
              "interval: inf above sup is refused");
    }
    check(raises([] { Interval(vec({0, 0}), vec({1})); }, Error::wrong_input_in_constructor),
          "interval: bounds of two shapes are refused");
    const Interval M = Interval::matrix(Tensor::zeros({2, 3}), Tensor::ones({2, 3}));
    check(M.inf().shape() == Shape{2, 3} && M.dim(1) == 2 && M.dim(2) == 3,
          "interval: a matrix interval");
}

/// The constrained zonotope {c + G' b | A b = rhs} holds the points of its factors; without
/// constraints it is the zonotope; a factor polytope with inequalities is refused.
void con_zonotopes_hold_their_points() {
    Rng rng(103);
    for (int t = 0; t < 8; ++t) {
        const int64_t n = 2 + t % 2, h = 3 + t % 2;
        const Vector c = rng.uniform(std::size_t(n), -2, 2);
        const Vector G = rng.uniform(std::size_t(n * h), -1, 1);
        const Vector A = rng.uniform(std::size_t(h), -1, 1);
        const Vector b = rng.uniform(std::size_t(h), -0.9, 0.9);
        const Tensor Gt = Tensor::from_data(G, {h, n});
        const ConZonotope cz(vec(c), Gt, Tensor::from_data(A, {1, h}), vec({dot(A, b)}));
        check(cz.dim() == n && cz.nr_generators() == h && cz.generators().shape() == Shape{h, n},
              "conZonotope: the dimension and the generators");
        check(cz.contains(vec(point_of(c, G, b)), "exact").all(),
              "conZonotope: the point of factors with A b = rhs");
        // the constraint cuts: the support is at most that of the zonotope, and the factors count
        const ConZonotope free(vec(c), Gt);
        check(free.A().shape() == Shape{0, h} && free.b().numel() == 0,
              "conZonotope: no constraints");
        for (int k = 0; k < 3; ++k) {
            const Vector d = rng.normal(std::size_t(n), 1.0);
            check(close(free.support_function(vec(d)).item(), zonotope_support(c, G, d), 1e-7),
                  "conZonotope: without constraints it is the zonotope");
            check(cz.support_function(vec(d)).item() <= zonotope_support(c, G, d) + 1e-7,
                  "conZonotope: a constraint only cuts");
        }
    }
    check(raises(
              [] {
                  ConZonotope(vec({0, 0}), Tensor::eye(2),
                              Polytope(Tensor::eye(2), Tensor::ones({2})));
              },
              Error::wrong_input_in_constructor),
          "conZonotope: inequalities in the factor polytope are refused");
    const ConZonotope same(vec({0, 0}), Tensor::eye(2),
                           Polytope::equalities(Tensor::ones({1, 2}), vec({1})));
    check(same.contains(vec({0.5, 0.5}), "exact").all() &&
              !same.contains(vec({0.5, 0}), "exact").all(),
          "conZonotope: of a factor polytope");
}

/// The bundle holds the common points of its members; no member and unlike members are refused.
void bundles_hold_the_common_points() {
    Rng rng(104);
    for (int t = 0; t < 8; ++t) {
        const int64_t n = dim_of(t);
        const Vector p = rng.uniform(std::size_t(n), -1, 1);
        std::vector<Zonotope> members;
        for (int k = 0; k < 3; ++k) {
            // a box around a center near p, so that p is in every member
            Vector c = p;
            for (double &value : c) {
                value += rng.uniform(-0.4, 0.4);
            }
            members.emplace_back(vec(c), Tensor::eye(n) * 0.5);
        }
        const ZonoBundle B(members);
        check(B.dim() == n && B.zonotopes().size() == 3 && B.contains(vec(p), "exact").all(),
              "zonoBundle: a common point");
        // a point outside the first member is outside the bundle
        Vector out = members.front().center().data();
        out[0] += 0.6;
        check(!B.contains(vec(out), "exact").all(), "zonoBundle: a point outside a member");
        // an interval around the common point meets the bundle, one far away does not
        const Interval near(vec(p) - 0.01, vec(p) + 0.01), far(vec(p) + 5.0, vec(p) + 6.0);
        // through the table of the pairs, as a caller of two sets of any class
        check(is_intersecting(Set(B), Set(near)) && !is_intersecting(Set(B), Set(far)),
              "zonoBundle: what an interval meets");
    }
    // lists that make no bundle
    check(raises([] { ZonoBundle(std::vector<Zonotope>{}); }, Error::wrong_input_in_constructor),
          "zonoBundle: no member is refused");
    check(raises(
              [] {
                  ZonoBundle(
                      {Zonotope(vec({0}), Tensor::eye(1)), Zonotope(vec({0, 0}), Tensor::eye(2))});
              },
              Error::wrong_input_in_constructor),
          "zonoBundle: members of two dimensions are refused");
}

/// A constant evaluates to itself, a range model holds its range; wrong inputs are refused.
void taylor_models_hold_their_values() {
    Rng rng(105);
    for (int t = 0; t < 12; ++t) {
        const int64_t vars = t % 4;
        const int order = 1 + t % 5;
        const double c = t == 0 ? 0.0 : rng.uniform(-3, 3);
        const Taylm one = Taylm::constant(c, vars, order);
        const std::array<double, 2> b = one.bounds();
        check(one.num_vars() == vars && one.max_order() == order && b[0] == c && b[1] == c,
              "taylm: a constant has its value as bounds");
        check(one.get_coef().size() == std::size_t(c != 0.0), "taylm: no term of a zero");
        const double lo = rng.uniform(-3, 3), hi = lo + rng.uniform(0, 2);
        const Taylm range = Taylm::from_range(lo, hi, vars, order);
        const std::array<double, 2> r = range.bounds();
        check(close(r[0], lo, 1e-15) && close(r[1], hi, 1e-15) && range.num_vars() == vars,
              "taylm: the model of a range has its bounds");
        const std::array<double, 2> rem = range.remainder();
        check(rem[0] == -rem[1] && rem[1] >= 0, "taylm: the remainder around the midpoint");
    }
    // refusals
    check(raises([] { Taylm::from_range(1, 0, 1); }, Error::wrong_value),
          "taylm: an empty range is refused");
    check(raises([] { Taylm::constant(1, -1); }, Error::wrong_value),
          "taylm: a negative number of variables is refused");
}

/// A level set holds the points that satisfy every constraint, with its derivatives.
void level_sets_hold_their_points() {
    Rng rng(106);
    for (int t = 0; t < 12; ++t) {
        const int64_t n = 2 + t % 3;
        const Vector a = rng.uniform(std::size_t(n), -1, 1);
        const double r = rng.uniform(0.2, 1.5);
        // f = a'x + |x|^2 - r^2, g = x0 x1 - r
        Expr f = -r * r;
        for (int64_t i = 0; i < n; ++i) {
            f = f + Expr::var(int(i)) * Expr::var(int(i)) + a[std::size_t(i)] * Expr::var(int(i));
        }
        // the second constraint is strict
        const Expr g = Expr::var(0) * Expr::var(1) - r;
        const LevelSet L({f, g}, n, {CompOp::le, CompOp::lt});
        // membership and the derivatives at random points
        check(L.dim() == n && L.num_equations() == 2, "levelSet: dimension and constraints");
        for (int k = 0; k < 8; ++k) {
            const Vector x = rng.uniform(std::size_t(n), -1.5, 1.5);
            double value = dot(a, x) + dot(x, x) - r * r;
            const bool inside = value <= 0 && x[0] * x[1] - r < 0;
            check(L.contains(vec(x)).all() == inside, "levelSet: the constraints decide");
            for (int64_t j = 0; j < n; ++j) {
                const double d = 2 * x[std::size_t(j)] + a[std::size_t(j)];
                check(close(L.gradient(0, j).eval(x), d), "levelSet: the gradient");
            }
        }
    }
    const Vector x{0.3, -7};
    check(!LevelSet::empty(2).contains(vec(x)).all() && LevelSet::inf(2).contains(vec(x)).all(),
          "levelSet: the empty set and R^n");
    const Expr x1 = Expr::var(1);
    check(raises([&] { LevelSet(x1, 1, CompOp::le); }, Error::wrong_input_in_constructor),
          "levelSet: a state beyond n is refused");
    check(raises([] { LevelSet(std::vector<Expr>{}, 1, {}); }, Error::wrong_input_in_constructor),
          "levelSet: no constraint is refused");
    check(raises([&] { LevelSet({x1}, 2, {CompOp::le, CompOp::lt}); },
                 Error::wrong_input_in_constructor),
          "levelSet: one comparison per constraint");
}

/// The empty object of a polytope: without rows it is R^n, without vertices the empty set.
void empty_objects_answer_as_their_sets() {
    for (int t = 0; t < 4; ++t) {
        const int64_t n = dim_of(t);
        const Polytope all = Polytope::inf(n);
        check(all.representsa("fullspace") && !all.representsa("emptySet") &&
                  !all.representsa("point") && !all.representsa("origin") &&
                  !all.representsa("hyperplane") && all.representsa("polytope") &&
                  all.representsa("convexSet") && all.representsa("interval"),
              "polytope: without rows it is R^n");
        const Polytope none(Tensor::zeros({0, n}));
        check(none.representsa("emptySet") && !none.representsa("fullspace") &&
                  !none.representsa("point") && !none.representsa("origin"),
              "polytope: without vertices it is empty");
    }
    // a set with rows is no empty object: it is tested
    const Polytope box(Tensor::eye(2), Tensor::ones({2}));
    check(!box.representsa("fullspace") && !box.representsa("emptySet") &&
              box.representsa("polytope") && !box.representsa("probZonotope"),
          "polytope: with rows it is tested");
    check(raises([&] { box.representsa("cube"); }, Error::wrong_value),
          "polytope: an unknown type is refused");
    check(raises([&] { box.representsa("zonotope"); }, Error::not_supported),
          "polytope: the comparison with a zonotope is refused");
}

/// A matrix polytope holds its vertex matrices; without one it is the empty set.
void matrix_polytopes_hold_their_vertices() {
    Rng rng(107);
    for (int t = 0; t < 6; ++t) {
        const int64_t r = 1 + t % 2, c = 2, p = 1 + t % 3;
        const Vector W = rng.uniform(std::size_t(p * r * c), -2, 2);
        const Polytope P = Polytope::matrix(Tensor::from_data(W, {p, r, c}));
        const Interval I = P.interval_matrix();
        const Vector lo = I.inf().data(), hi = I.sup().data();
        check(P.elem_rank() == 2 && P.dim(1) == r && P.dim(2) == c &&
                  I.inf().shape() == Shape{r, c},
              "matPolytope: the shape of the matrices");
        // the bounds are the entrywise hull of the vertex matrices
        bool hull = true;
        for (std::size_t j = 0; j < std::size_t(r * c); ++j) {
            double least = W[j], most = W[j];
            for (std::size_t k = 1; k < std::size_t(p); ++k) {
                least = std::fmin(least, W[k * std::size_t(r * c) + j]);
                most = std::fmax(most, W[k * std::size_t(r * c) + j]);
            }
            hull = hull && close(lo[j], least) && close(hi[j], most);
        }
        check(hull && !P.representsa("emptySet"), "matPolytope: the hull of the vertices");
    }
    check(Polytope::matrix(Tensor::zeros({0, 2, 2})).representsa("emptySet"),
          "matPolytope: without a vertex it is empty");
}

/// The base class reports the class, the dimension and the empty members.
void sets_report_class_dimension_and_emptiness() {
    for (int t = 0; t < 4; ++t) {
        const int64_t n = dim_of(t);
        const Zonotope Z(Tensor::zeros({n}), Tensor::eye(n));
        const Interval I = Z.interval(), E = Interval::empty(n);
        const std::vector<const ContSet *> sets{&Z, &I, &E};
        for (const ContSet *S : sets) {
            check(S->dim() == n, "contSet: the dimension");
        }
        check(Z.class_id() == ClassId::zonotope && Z.class_name() == "Zonotope" &&
                  I.class_id() == ClassId::interval && I.class_name() == "Interval",
              "contSet: the class");
        check(E.representsa("emptySet") && !I.representsa("emptySet") && E.empty_mask().any() &&
                  !I.empty_mask().any(),
              "contSet: the empty members");
    }
}

/// A commutative operation of two classes gives one result in either order, the class of lower
/// precedence deciding; contains is not commutative.
void pairs_are_reordered() {
    Rng rng(108);
    for (int t = 0; t < 10; ++t) {
        const int64_t n = dim_of(t);
        const Vector c = rng.uniform(std::size_t(n), -1, 1);
        const Zonotope Z(vec(c), Tensor::eye(n) * rng.uniform(0.1, 1));
        const Interval I(Tensor::ones({n}) * -rng.uniform(0.1, 1), Tensor::ones({n}));
        const Set a = plus(Z, I), b = plus(I, Z);
        const Vector d = rng.normal(std::size_t(n), 1.0);
        check(a.is<Zonotope>() && b.is<Zonotope>() &&
                  close(a->support_function(vec(d)).item(), b->support_function(vec(d)).item()),
              "reorder: plus in either order");
        check(is_intersecting(Z, I) == is_intersecting(I, Z), "reorder: is_intersecting");
        const Interval big(Tensor::ones({n}) * -9.0, Tensor::ones({n}) * 9.0);
        check(contains(big, Z) && !contains(Z, big), "reorder: contains keeps its order");
    }
    check(is_commutative(BinaryOp::plus) && !is_commutative(BinaryOp::contains) &&
              !is_commutative(BinaryOp::cart_prod),
          "reorder: which operations commute");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    zonotopes_hold_their_points();
    intervals_are_their_bounds();
    con_zonotopes_hold_their_points();
    bundles_hold_the_common_points();
    taylor_models_hold_their_values();
    level_sets_hold_their_points();
    empty_objects_answer_as_their_sets();
    matrix_polytopes_hold_their_vertices();
    sets_report_class_dimension_and_emptiness();
    pairs_are_reordered();
    return test::finish("cont_set constructors");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
