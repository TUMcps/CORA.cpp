// test_cont_set_support_vector - the point of a set that is farthest in a direction

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/supportFunc.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// By hand on the box [0, 2] x [-1, 1] in the classes that hold it.
void box_by_hand(const std::string &b) {
    const Interval box(vec({0.0, -1.0}), vec({2.0, 1.0}));
    const Zonotope Z(box);
    const std::vector<Set> sets = {
        box,         Z, Polytope(box), Polytope(box.vertices()), ConZonotope(Z), ZonoBundle({Z, Z}),
        Polygon(box)};
    const Tensor d = vec({1.0, -2.0});
    for (const Set &S : sets) {
        const std::string name = b + ": " + S.class_name();
        const auto [rho, x, factors] = S->support_vector(d);
        check(test::close(rho.item(), 4.0) && test::close(x, {2.0, -1.0}), name + ": upper");
        const SupportVector least = S->support_vector(d, "lower");
        check(test::close(least.value.item(), -2.0) && test::close(least.x, {0.0, 1.0}),
              name + ": lower");
        // the value of the support function, bit for bit
        check(rho.data() == S->support_function(d).data(), name + ": the value");
    }
}

/// The point lies in the set and attains the value, for random sets and a batch of directions.
void inside_and_attained(const std::string &b) {
    Rng rng(7);
    const Tensor D({{1.0, 0.5, -0.2}, {-1.0, 2.0, 0.0}, {0.3, 0.1, 1.0}});
    const Zonotope Z = Zonotope::generate_random(rng, 3);
    const std::vector<Set> sets = {Z, Z.interval(), Ellipsoid::generate_random(rng, 3),
                                   Capsule::generate_random(rng, 3), Polytope(Z.vertices())};
    for (const Set &S : sets) {
        for (const auto *type : {"upper", "lower"}) {
            const SupportVector best = S->support_vector(D, type);
            check(best.value.shape() == Shape{3} && best.x.shape() == Shape{3, 3} &&
                      test::close(best.value, S->support_function(D, type).data()),
                  b + ": " + S.class_name() + ": a batch of directions, " + type);
            check(test::close(best.x.multiply(D).sum(-1), best.value.data(), 1e-8),
                  b + ": " + S.class_name() + ": attained, " + type);
            check(S->contains(best.x, "exact", Tol{1e-6}).all(),
                  b + ": " + S.class_name() + ": inside, " + type);
        }
    }
    // a batch of zonotopes
    const Zonotope two(Tensor({{0.0}, {5.0}}), Tensor::from_data({1.0, 2.0}, {2, 1, 1}));
    check(test::close(two.support_vector(vec({1.0})).x, std::vector<double>{1.0, 7.0}),
          b + ": a batch of zonotopes");
}

/// A class with an upper bound only, an unknown type, and a direction of another dimension.
void refusals() {
    const Zonotope Z(vec({0.0}), Tensor({{1.0}}));
    const Tensor d = vec({1.0});
    check(test::raises([&] { PolyZonotope(Z).support_vector(d); }, Error::noops), "an upper bound");
    check(test::raises([&] { Z.support_vector(d, "range"); }, Error::wrong_value), "a type");
    check(test::raises([&] { Z.support_vector(vec({1.0, 0.0})); }, Error::dimension_mismatch),
          "a direction");
    const ConZonotope cz(vec({0.0}), Tensor({{1.0}}), Tensor({{1.0}}), vec({0.5}));
    check(test::raises([&] { cz.support_vector(Tensor({{1.0}, {-1.0}})); }, Error::not_supported),
          "a program per direction");
    ChecksScope off(false);
    check(test::close(Z.support_vector(d).x, {1.0}), "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        box_by_hand(b);
        inside_and_attained(b);
    });
    refusals();
    return test::finish("cont_set support_vector");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
