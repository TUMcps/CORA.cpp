// test_cont_set_representsa_as - the set converted into the class that it represents

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff, Tobias Ladner
// CORA: contSet/@contSet/representsa.m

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
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether two sets have the same support function along 60 random directions, up to tol.
bool same_set(const ContSet &S, const ContSet &T, Rng &rng, double tol = 1e-7) {
    for (int k = 0; k < 60; ++k) {
        const std::vector<double> d = test::random_direction(rng, int(S.dim()));
        if (!test::close(test::support(S, d), test::support(T, d), tol)) {
            return false;
        }
    }
    return S.dim() == T.dim();
}

/// Whether the polynomial zonotope T of the box S holds the same points: every random point of T is
/// in S, and the bounds of T along random directions are at least those of S.
bool same_points(const ContSet &S, const ContSet &T, Rng &rng) {
    const Interval box = S.interval();
    const Tensor x = T.rand_point(200, rng);
    const bool inside =
        (x - box.inf()).min().item() >= -1e-9 && (box.sup() - x).min().item() >= -1e-9;
    bool above = true;
    for (int k = 0; k < 60; ++k) {
        const std::vector<double> d = test::random_direction(rng, int(S.dim()));
        above = above && test::support(T, d) >= test::support(S, d) - 1e-7;
    }
    return inside && above;
}

/// Every kind that a box in some class is, converted: the class is the asked one and the set the
/// same. A pair that is refused names the classes.
void a_box_in_every_class(const std::string &b) {
    Rng rng(5);
    const Interval box(vec({0.0, -1.0}), vec({2.0, 1.0}));
    const Zonotope Z(box);
    const std::vector<Set> sets = {
        box, Z, Polytope(box), ConZonotope(Z), ZonoBundle({Z, Z}), PolyZonotope(Z)};
    const std::vector<std::pair<std::string, std::string>> kinds = {
        {"interval", "Interval"},       {"zonotope", "Zonotope"},
        {"polytope", "Polytope"},       {"conZonotope", "ConZonotope"},
        {"zonoBundle", "ZonoBundle"},   {"polyZonotope", "PolyZonotope"},
        {"conPolyZono", "ConPolyZono"}, {"parallelotope", "Zonotope"}};
    int converted = 0;
    for (const Set &S : sets) {
        for (const auto &[type, name] : kinds) {
            const std::string what = b + ": " + S.class_name() + " as " + type;
            // a comparison that the class refuses, or a conversion that does not exist
            std::optional<Set> T;
            try {
                T = S->representsa_as(type);
            } catch (const Error &e) {
                check(e.id() == Error::not_supported, what + " is refused");
                continue;
            }
            check(T.has_value() == S->representsa(type), what + ": the answer");
            if (T) {
                ++converted;
                check(T->class_name() == name, what + ": the class");
                check(type == "polyZonotope" ? same_points(S, *T, rng) : same_set(S, *T, rng),
                      what + ": the set");
            }
        }
    }
    check(converted >= 30, b + ": most kinds are converted");
}

/// The kinds that are no class: a point, the origin, a halfspace, a hyperplane, the empty set, the
/// whole space and the convex set.
void special_kinds(const std::string &b) {
    const Zonotope p(vec({1.0, 2.0}), Tensor::zeros({0, 2}));
    const std::optional<Set> point = p.representsa_as("point");
    check(point && test::close(point->as<Interval>().inf(), {1.0, 2.0}, 0) &&
              test::close(point->as<Interval>().sup(), {1.0, 2.0}, 0),
          b + ": a point is [p, p]");
    check(!p.representsa_as("origin") && !p.representsa_as("fullspace"), b + ": and no other");
    const std::optional<Set> origin = Zonotope::origin(2).representsa_as("origin");
    check(origin && test::close(origin->as<Interval>().sup(), {0.0, 0.0}, 0), b + ": the origin");
    // a halfspace and the set itself
    const Polytope H(Tensor({{1.0, 1.0}}), vec({1.0}));
    const std::optional<Set> half = H.representsa_as("halfspace");
    check(half && half->as<Polytope>().contains(vec({0.0, 0.0})).all(), b + ": a halfspace");
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}));
    check(Z.representsa_as("convexSet")->is<Zonotope>(), b + ": a convex set is itself");
    // CORA returns a polytope of dimension 0 for the first, and Z itself with res = false
    const std::optional<Set> P = Z.representsa_as("polytope");
    check(P && P->get().dim() == 2 &&
              P->as<Polytope>().contains(vec({2.0, 2.0}), "exact", 1e-9).all() &&
              !P->as<Polytope>().contains(vec({2.0, -0.1})).all(),
          b + ": a zonotope as a polytope");
    check(!Z.representsa_as("parallelotope").has_value(), b + ": not a parallelotope: no set");
    // near an interval up to a tolerance
    const Zonotope tilted(vec({0.0, 0.0}), Tensor({{1.0, 1e-7}, {0.0, 1.0}}));
    check(!tilted.representsa_as("interval") && tilted.representsa_as("interval", 1e-6),
          b + ": up to a tolerance");
}

/// The empty set in the classes that have one, the unbounded box and an ellipsoid.
void empty_unbounded_and_curved() {
    const Interval none = Interval::empty(2);
    check(none.representsa_as("emptySet")->is<EmptySet>(), "empty: emptySet");
    check(none.representsa_as("polytope")->as<Polytope>().representsa("emptySet"),
          "empty: polytope");
    check(none.representsa_as("conZonotope")->is<ConZonotope>(), "empty: conZonotope");
    check(!none.representsa_as("point"), "empty: no point");
    check(test::raises([&] { none.representsa_as("zonotope"); }, Error::not_supported, "empty"),
          "empty: no zonotope");
    const Interval all = Fullspace(2).representsa_as("interval")->as<Interval>();
    check(all.representsa("fullspace") && all.representsa_as("fullspace")->is<Fullspace>(),
          "the whole space");
    // a ball
    const Ellipsoid ball(vec({1.0, 0.0}), Tensor({{4.0, 0.0}, {0.0, 4.0}}));
    check(ball.representsa_as("ellipsoid")->is<Ellipsoid>() &&
              ball.representsa_as("conPolyZono")->is<ConPolyZono>() &&
              ball.representsa_as("levelSet")->as<LevelSet>().contains(vec({2.9, 0.0})).all(),
          "a ball");
    check(test::raises([&] { ball.representsa_as("capsule"); }, Error::not_supported, "Capsule"),
          "a conversion that does not exist");
    // a segment is a zonotope
    const Capsule segment(vec({0.0, 0.0}), vec({1.0, 1.0}), 0.0);
    Rng rng(6);
    check(same_set(segment, segment.representsa_as("zonotope").value(), rng), "a segment");
}

/// The answer of representsa is unchanged, an unknown type is refused, also through a Set.
void refusals() {
    const Interval box(vec({0.0, -1.0}), vec({2.0, 1.0}));
    check(test::raises([&] { box.representsa_as("ball"); }, Error::wrong_value), "an unknown type");
    ChecksScope off(false);
    check(box.representsa_as("zonotope")->is<Zonotope>(), "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        a_box_in_every_class(b);
        special_kinds(b);
    });
    empty_unbounded_and_curved();
    refusals();
    return test::finish("cont_set representsa_as");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
