// test_zonotope_intersect - zonotope intersect: boxes exactly, other zonotopes by averaging

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       03-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Amr Alanwar
// CORA: contSet/@zonotope/and_.m
// CORA: contSet/@zonotope/private/priv_andAveraging.m
// PROPERTY: contSet/@zonotope/and_.m
// PROPERTY: contSet/@zonotope/private/priv_andAveraging.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Two boxes intersect exactly, with either method; the result is a box.
void boxes_intersect_exactly(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const Zonotope Z2(vec({1.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 0.5}}));
    for (const std::string method : {"conZonotope", "averaging"}) {
        const Zonotope R = Z.intersect(Z2, method);
        check(close(R.center(), std::vector<double>{0.5, 0}, 0), b + ": " + method + ": center");
        check(close(R.generators(), std::vector<double>{0.5, 0, 0, 0.5}, 0),
              b + ": " + method + ": the box [0,1]x[-0.5,0.5]");
    }
    const Zonotope touching = Z.intersect(Zonotope(vec({2.0, 0.0}), Tensor({{1.0, 0.0}})));
    check(close(touching.center(), std::vector<double>{1, 0}, 0) &&
              touching.generators().shape() == std::vector<int64_t>({0, 2}),
          b + ": boxes that touch meet in a point");
    const Interval I(vec({0.0, -2.0}), vec({0.5, 2.0}));
    check(close(Z.intersect(I).center(), std::vector<double>{0.25, 0}, 0),
          b + ": with an interval");
    check(intersect(Z, I).is<Zonotope>(), b + ": through the registry");
}

/// Averaging two zonotopes that are not boxes: equal weights for equal zonotopes, and the
/// 1 / trace(G G') weights otherwise.
void averaging_weights(const std::string &b) {
    const Zonotope Z(vec({1.0, 0.0}), Tensor({{1.0, 1.0}, {1.0, -1.0}}));
    const Zonotope same = Z.intersect(Z, "averaging");
    cora::Rng rng(20);
    for (int k = 0; k < 20; ++k) {
        const std::vector<double> d = test::random_direction(rng, 2);
        check(close(test::support(same, d), test::support(Z, d), 1e-12),
              b + ": Z and Z average to Z");
    }
    const Zonotope Z2(vec({0.0, 1.0}), Tensor({{2.0, 0.0}, {0.0, 2.0}}));
    const Zonotope R = Z.intersect(Z2, "averaging");
    // traces 4 and 8: weights 2/3 and 1/3
    check(close(R.center(), std::vector<double>{2.0 / 3.0, 1.0 / 3.0}, 1e-12),
          b + ": weighted center");
    check(close(R.generators(),
                std::vector<double>{2.0 / 3, 2.0 / 3, 2.0 / 3, -2.0 / 3, 2.0 / 3, 0, 0, 2.0 / 3},
                1e-12),
          b + ": weighted generators");
}

/// Stated property: a point in both zonotopes is in the average (found by sampling the first one).
void averaging_contains_the_intersection(const std::string &b) {
    cora::Rng rng(21);
    int shared = 0;
    for (int trial = 0; trial < 20; ++trial) {
        const Zonotope Z = Zonotope::generate_random(rng, 2, std::nullopt, 4);
        const Zonotope other = Zonotope::generate_random(rng, 2, std::nullopt, 4);
        const Zonotope Z2(Z.center() + test::vec({0.3, -0.2}),
                          Z.generators() * 0.8 + other.generators() * 0.4);
        const Zonotope R = Z.intersect(Z2, "averaging");
        const Tensor points = Z.rand_point(60, rng);
        for (int k = 0; k < 60; ++k) {
            const Tensor x = points.slice(-2, k, k + 1);
            if (!Z2.contains(x)) {
                continue;
            }
            ++shared;
            check(R.contains(x, "exact", 1e-9), b + ": a common point stays in the average");
        }
    }
    check(shared > 5, b + ": the property was exercised");
}

/// The default method: every common point is in the result, which lies in no larger box than either
/// set; the operator gives the same set.
void by_constrained_zonotope(const std::string &b) {
    Rng rng(11);
    int shared = 0;
    for (int round = 0; round < 10; ++round) {
        const Zonotope Z1 = Zonotope::generate_random(rng, 2, std::nullopt, 4);
        const Tensor c = Z1.center() + vec(rng.uniform(2, -0.5, 0.5));
        const Zonotope Z2(c, Tensor({{1.0, 0.5}, {-0.3, 0.8}, {0.2, 0.1}}));
        const Zonotope R = Z1.intersect(Z2);
        const Tensor P = Z2.rand_point(60, rng);
        for (int64_t k = 0; k < 60; ++k) {
            const Tensor x = P.slice(0, k, k + 1).squeeze(0);
            if (Z1.contains(x, "exact", 0.0).all()) {
                ++shared;
                check(R.contains(x, "exact", 1e-7).all(), b + ": a common point (conZonotope)");
            }
        }
        const Set S = Set(Z1) & Set(Z2);
        check(test::close(S.as<Zonotope>().generators(), R.generators(), 0), b + ": Z1 & Z2");
    }
    check(shared > 20, b + ": common points were drawn");
    // diamonds around 0 and (1, 0): the common diamond has the x-range [0, 1]
    const Tensor G = Tensor({{0.5, 0.5}, {0.5, -0.5}});
    const Interval I =
        Zonotope(vec({0.0, 0.0}), G).intersect(Zonotope(vec({1.0, 0.0}), G)).interval();
    check(I.contains(vec({0.0, 0.0}), 1e-8).all() && I.contains(vec({1.0, 0.0}), 1e-8).all() &&
              I.contains(vec({0.5, 0.5}), 1e-8).all(),
          b + ": the corners of the common diamond");
}

/// Refusals: an unknown method, sets that do not meet, another dimension.
void refusals_and_their_switch() {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 1.0}, {1.0, -1.0}}));
    const Zonotope box(vec({5.0, 5.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    check(test::raises([&] { Z.intersect(Z + vec({9.0, 0.0})); }, Error::empty_set),
          "intersect: disjoint diamonds");
    check(test::raises([&] { Z.intersect(Z, "exact"); }, Error::wrong_value),
          "intersect: unknown method");
    check(test::raises(
              [&] { box.intersect(Zonotope(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}))); },
              Error::empty_set),
          "intersect: disjoint boxes");
    check(test::raises([&] { Z.intersect(Zonotope(vec({0.0}), Tensor({{1.0}}))); },
                       Error::dimension_mismatch),
          "intersect: dimensions 2 and 1");
    const Tensor on = Z.intersect(Z, "averaging").generators();
    ChecksScope off(false);
    check(test::close(Z.intersect(Z, "averaging").generators(), on, 0),
          "intersect: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        boxes_intersect_exactly(b);
        averaging_weights(b);
        averaging_contains_the_intersection(b);
        by_constrained_zonotope(b);
    });
    refusals_and_their_switch();
    return test::finish("zonotope intersect");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
