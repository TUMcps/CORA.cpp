// test_cont_set_converted_pairs - pairs of classes that convert one operand

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Niklas Kochdumper, Victor Gassmann
// CORA: contSet/@polytope/plus.m
// CORA: contSet/@polytope/and_.m
// CORA: contSet/@polytope/cartProd_.m
// CORA: contSet/@polyZonotope/plus.m
// CORA: contSet/@polyZonotope/cartProd_.m
// CORA: contSet/@ellipsoid/plus.m
// CORA: contSet/@conPolyZono/and_.m
// CORA: contSet/@conPolyZono/cartProd_.m
// CORA: contSet/@conPolyZono/convHull_.m
// CORA: contSet/@conPolyZono/plus.m
// CORA: contSet/@zonoBundle/convHull_.m
// CORA: contSet/@interval/contains_.m
// CORA: contSet/@zonotope/contains_.m
// CORA: contSet/@conZonotope/contains_.m
// CORA: contSet/@capsule/contains_.m
// CORA: contSet/@ellipsoid/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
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
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The square [-1, 1]^2, scaled by r, in every polytopic class.
std::vector<Set> squares(double r) {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{r, 0.0}, {0.0, r}}));
    return {Z.interval(),           Z,
            Polytope(Z.interval()), ConZonotope(Z),
            ZonoBundle({Z, Z}),     PolyZonotope(Z),
            ConPolyZono(Z)};
}

/// Convex sets of the plane, one per class with points inside.
std::vector<Set> some_sets() {
    const Zonotope Z(vec({0.5, 1.0}), Tensor({{1.0, 0.2}, {0.0, 0.5}, {0.3, 0.3}}));
    const ConZonotope cz(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.5, 0.5}}),
                         Tensor({{1.0, 1.0, 1.0}}), vec({1.0}));
    return {Z,
            Interval(vec({0.0, 0.0}), vec({1.0, 2.0})),
            Polytope(Tensor({{0.0, 0.0}, {2.0, 0.0}, {0.0, 1.0}})),
            cz,
            ZonoBundle({Z, Zonotope(vec({0.0, 1.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}))}),
            PolyZonotope(Z),
            ConPolyZono(cz),
            Ellipsoid(vec({0.5, 0.5}), Tensor({{1.0, 0.3}, {0.3, 0.5}})),
            Capsule(vec({0.5, 0.5}), vec({1.0, 0.0}), 0.5)};
}

/// Points of the set; those of a constrained polynomial zonotope are points of the polytope it was
/// made of.
Tensor points_of(const Set &S, int64_t N, Rng &rng) {
    if (S->class_id() != ClassId::con_poly_zono) {
        return S->rand_point(N, rng);
    }
    return S.as<ConPolyZono>().con_zonotope().rand_point(N, rng);
}

/// Whether the set of a pair is implemented and gives a set; a refusal other than "no operation" is
/// a failure.
bool implemented(BinaryOp op, const Set &A, const Set &B) {
    for (const BinaryPair &p : binary_pairs()) {
        const bool same = p.left == A.class_name() && p.right == B.class_name();
        const bool swapped = p.left == B.class_name() && p.right == A.class_name();
        if (p.op == op && (same || (is_commutative(op) && swapped))) {
            return true;
        }
    }
    return false;
}

/// Whether no point (rows) is farther in a direction than the set.
bool encloses(const Set &S, const Tensor &points, Rng &rng) {
    for (int k = 0; k < 12; ++k) {
        const std::vector<double> d = test::random_direction(rng, int(S->dim()));
        const double bound = S->support_function(vec(d)).item();
        if (points.matmul(test::column(d)).max().item() > bound + 1e-6) {
            return false;
        }
    }
    return true;
}

/// Sums, products, hulls: the result holds the results of points of the operands.
void operations_enclose(const std::string &b) {
    Rng rng(3);
    int pairs = 0;
    for (const Set &A : some_sets()) {
        for (const Set &B : some_sets()) {
            const std::string name = b + ": " + A.class_name() + ", " + B.class_name() + ": ";
            const Tensor x = points_of(A, 40, rng), y = points_of(B, 40, rng);
            if (implemented(BinaryOp::plus, A, B)) {
                check(encloses(plus(A, B), x + y, rng), name + "plus");
                ++pairs;
            }
            if (implemented(BinaryOp::cart_prod, A, B)) {
                const Set S = cart_prod(A, B);
                check(S->dim() == 4 && encloses(S, Tensor::concat({x, y}, 1), rng),
                      name + "cart_prod in order");
            }
            // the hull too; around two ellipsoids it needs a semidefinite program
            const bool ellipsoids =
                A->class_id() == ClassId::ellipsoid && B->class_id() == ClassId::ellipsoid;
            if (!ellipsoids && implemented(BinaryOp::convex_hull, A, B)) {
                const Set S = convex_hull(A, B);
                check(encloses(S, Tensor::concat({x, y, (x + y) * 0.5}, 0), rng),
                      name + "convex_hull");
            }
        }
    }
    check(pairs > 60, b + ": most pairs have a sum");
}

/// Intersections: the points of A that the polytopic set B holds are in the result.
void intersections_enclose(const std::string &b) {
    Rng rng(5);
    for (const Set &A : some_sets()) {
        for (const Set &B : squares(0.8)) {
            if (B->class_id() == ClassId::con_poly_zono ||
                B->class_id() == ClassId::poly_zonotope ||
                !implemented(BinaryOp::intersect, A, B)) {
                continue;
            }
            const Tensor x = points_of(A, 200, rng);
            const Tensor in = B->contains(x).tensor();
            std::vector<double> kept;
            for (int64_t k = 0; k < x.size(0); ++k) {
                if (in.data()[std::size_t(k)] != 0.0) {
                    kept.push_back(x.data()[std::size_t(2 * k)]);
                    kept.push_back(x.data()[std::size_t(2 * k + 1)]);
                }
            }
            check(!kept.empty() &&
                      encloses(intersect(A, B),
                               Tensor::like(x, kept, {int64_t(kept.size() / 2), 2}), rng),
                  b + ": " + A.class_name() + " and " + B.class_name());
        }
    }
}

/// Exact results by hand: the square of radius 1 and of 2 in each pair of polytopic classes.
void squares_by_hand(const std::string &b) {
    Rng rng(9);
    const Tensor d = vec({1.0, 0.0}), diagonal = vec({1.0, 1.0});
    for (const Set &A : squares(1.0)) {
        for (const Set &B : squares(2.0)) {
            const std::string name = b + ": " + A.class_name() + ", " + B.class_name() + ": ";
            if (implemented(BinaryOp::plus, A, B)) {
                const Set sum = plus(A, B);
                const double value = sum->support_function(d).item();
                // the support function of a polynomial zonotope is a bound: its points are exact
                const bool points = sum->class_id() == ClassId::poly_zonotope;
                check(points ? value > 3.0 - 1e-7 : test::close(value, 3.0, 1e-7), name + "sum");
                check(!points || sum->rand_point(200, rng).abs().max().item() < 3.0 + 1e-7,
                      name + "points of the sum");
            }
            // a polynomial zonotope bounds its hull only
            const bool poly = A->class_id() == ClassId::poly_zonotope ||
                              A->class_id() == ClassId::con_poly_zono ||
                              B->class_id() == ClassId::poly_zonotope ||
                              B->class_id() == ClassId::con_poly_zono;
            if (implemented(BinaryOp::intersect, A, B) && !poly) {
                check(test::close(intersect(A, B)->support_function(diagonal).item(), 2.0, 1e-7),
                      name + "intersection");
            }
            if (implemented(BinaryOp::convex_hull, A, B) && !poly) {
                check(test::close(convex_hull(A, B)->support_function(diagonal).item(), 4.0, 1e-7),
                      name + "hull");
            }
        }
    }
    // CORA adds the ellipsoid around the box of the other set
    const Ellipsoid ball(Tensor::eye(2));
    const Interval box(vec({-1.0, -1.0}), vec({1.0, 1.0}));
    check(plus(Set(ball), Set(box)).class_name() == "Ellipsoid" &&
              plus(Set(ball), Set(box))->support_function(d).item() >= 2.0,
          b + ": ellipsoid + box holds the sum");
}

/// Containment: small sets lie in the large square, the large one in none of the small sets.
void containment(const std::string &b) {
    const std::vector<Set> small = {Set(Ellipsoid(Tensor::eye(2) * 0.25)),
                                    Set(Capsule(vec({0.0, 0.0}), vec({0.5, 0.0}), 0.25)),
                                    Set(EmptySet(2))};
    const std::vector<Set> large = {Set(Ellipsoid(Tensor::eye(2) * 9.0)),
                                    Set(Capsule(vec({0.0, 0.0}), vec({1.0, 0.0}), 3.0))};
    const auto ask = [&](const Set &A, const Set &B, bool expected) {
        if (implemented(BinaryOp::contains, A, B)) {
            check(contains(A, B) == expected, b + ": " + A.class_name() + " holds " +
                                                  B.class_name() + (expected ? " (yes)" : " (no)"));
        }
    };
    std::vector<Set> outer = squares(2.0), inner = squares(0.5);
    outer.insert(outer.end(), large.begin(), large.end());
    inner.insert(inner.end(), small.begin(), small.end());
    for (const Set &A : outer) {
        for (const Set &B : inner) {
            ask(A, B, true);
            ask(B, A, false);
        }
    }
    // a corner outside alone
    const Set disc = Ellipsoid(Tensor::eye(2) * 1.9);
    ask(disc, ConZonotope(Zonotope(vec({0.0, 0.0}), Tensor::eye(2))), false);
    // the empty polytope lies everywhere, an unbounded one in no bounded set
    ask(disc, Polytope::empty(2), true);
    ask(disc, Polytope(Tensor({{1.0, 0.0}}), vec({0.0})), false);
}

/// The product of two polynomial zonotopes by hand; their factors are independent.
void poly_product(const std::string &b) {
    const PolyZonotope P(vec({1.0}), Tensor({{2.0}}), Tensor({{0.5}}), Exponents{{2}}, {1});
    const PolyZonotope Q = P.cart_prod(P);
    check(Q.dim() == 2 && test::close(Q.center(), {1.0, 1.0}), b + ": the centers");
    check(test::close(Q.generators(), {2.0, 0.0, 0.0, 2.0}) &&
              test::close(Q.independent_generators(), {0.5, 0.0, 0.0, 0.5}),
          b + ": the blocks");
    check(Q.ids().size() == 2 && Q.ids()[0] != Q.ids()[1], b + ": new identifiers");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        operations_enclose(b);
        intersections_enclose(b);
        squares_by_hand(b);
        containment(b);
        poly_product(b);
    });
    return test::finish("cont_set converted pairs");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
