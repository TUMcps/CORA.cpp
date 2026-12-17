// test_ellipsoid_lplus - Ellipsoid::lplus, and plus with directions
//
// Hand case: two balls of radii 1 and 2 give the ball of radius 3 in every direction. The stated
// properties on random ellipsoids: the outer ellipsoid of a direction holds the sum (sampled sums
// of boundary points) and touches it in that direction (the support function agrees), the inner one
// lies in the sum (its points are sums of points), and plus with directions encloses the sum.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/private/priv_lplus.m
// CORA: contSet/@ellipsoid/private/priv_plusEllipsoid.m
// PROPERTY: contSet/@ellipsoid/private/priv_lplus.m
// PROPERTY: contSet/@ellipsoid/private/priv_plusEllipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "ellipsoid_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Two balls and a direction.
void lplus_hand_cases(const std::string &b) {
    const Ellipsoid E1(Tensor::eye(2)), E2(Tensor::eye(2) * 4.0);
    const Tensor L = Tensor({{1.0, 0.0}, {1.0, 1.0}});
    for (const std::string method : {"outer", "inner"}) {
        for (const Ellipsoid &E : Ellipsoid::lplus({E1, E2}, L, method)) {
            check(close(E.Q(), Tensor::eye(2) * 9.0, 1e-9),
                  b + ": the ball of radius 3, " + method);
        }
    }
    check(Ellipsoid::lplus({E1}, L).size() == 2 && Ellipsoid::lplus({E1}, L)[0].isequal(E1),
          b + ": one ellipsoid is its own sum");
}

/// The directions of a random pair: touching, holding, lying in.
void lplus_property(const std::string &b) {
    Rng rng(5);
    for (int k = 0; k < 6; ++k) {
        const Ellipsoid E1 = test::random_ellipsoid(rng, 3), E2 = test::random_ellipsoid(rng, 3);
        const Tensor L = test::normal_matrix(rng, 4, 3);
        const std::vector<Ellipsoid> outer = Ellipsoid::lplus({E1, E2}, L, "outer");
        const std::vector<Ellipsoid> inner = Ellipsoid::lplus({E1, E2}, L, "inner");
        const Tensor sums =
            test::ellipsoid_points(E1, rng, 400, true) + test::ellipsoid_points(E2, rng, 400, true);
        for (int64_t i = 0; i < 4; ++i) {
            const Tensor l = L.slice(0, i, i + 1).reshape({3});
            const double sum_support = (E1.support_function(l) + E2.support_function(l)).item();
            check(test::all_inside(outer[std::size_t(i)], sums, 1e-6),
                  b + ": the outer ellipsoid holds sums");
            check(std::abs(outer[std::size_t(i)].support_function(l).item() - sum_support) < 1e-8,
                  b + ": the outer ellipsoid touches the sum in the direction");
            // the inner ellipsoid does not reach beyond the sum in any sampled direction
            const Tensor D = test::normal_matrix(rng, 20, 3);
            bool below = inner[std::size_t(i)].support_function(l).item() <= sum_support + 1e-8;
            for (int64_t j = 0; j < 20; ++j) {
                const Tensor d = D.slice(0, j, j + 1).reshape({3});
                below =
                    below && inner[std::size_t(i)].support_function(d).item() <=
                                 (E1.support_function(d) + E2.support_function(d)).item() + 1e-8;
            }
            check(below, b + ": the inner ellipsoid does not reach beyond the sum");
        }
        // plus with directions encloses the sum, and the inner one is the first inner ellipsoid
        const Ellipsoid enclosure = E1.plus(E2, "outer", L);
        check(test::all_inside(enclosure, sums, 1e-6), b + ": plus with directions holds the sum");
        check(E1.plus(E2, "inner", L).isequal(inner.front()), b + ": plus inner is the first");
    }
}

/// An empty list, a bad method and the wrong directions are refused; the answer is the same with
/// the checks off.
void checks_and_their_switch() {
    const Ellipsoid E(Tensor::eye(2));
    const Tensor L = Tensor({{1.0, 0.0}});
    check(test::raises([&] { Ellipsoid::lplus({}, L); }, Error::wrong_value), "lplus: empty list");
    check(test::raises([&] { Ellipsoid::lplus({E}, L, "other"); }, Error::wrong_value),
          "lplus: method");
    check(
        test::raises([&] { Ellipsoid::lplus({E}, Tensor({{1.0, 0.0, 0.0}})); }, Error::wrong_value),
        "lplus: columns");
    const Ellipsoid on = Ellipsoid::lplus({E, E}, L).front();
    ChecksScope off(false);
    check(Ellipsoid::lplus({E, E}, L).front().isequal(on), "lplus: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        lplus_hand_cases(b);
        lplus_property(b);
    });
    checks_and_their_switch();
    return test::finish("ellipsoid lplus");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
