// test_con_poly_zono_rand_point - random points of a constrained polynomial zonotope
//
// With c = 0, G = I the points are the factors, so random constraints built through a random
// feasible factor vector (fixed seeds) are checked on the points directly: each satisfies them and
// lies in the box. The extreme points reach the minima of linear functions on a circle arc, and a
// set without feasible factors gives none.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/randPoint_.m
// PROPERTY: contSet/@conPolyZono/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The set of the factors a in [-1, 1]^3 with A (a0 a1, a2^2, a0) = b.
ConPolyZono aux_set(const std::vector<double> &A, double b) {
    return ConPolyZono(Tensor({0.0, 0.0, 0.0}),
                       Tensor::from_data({1, 0, 0, 0, 1, 0, 0, 0, 1}, {3, 3}),
                       {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, Tensor::from_data(A, {1, 3}),
                       Tensor::from_data({b}, {1}), {{1, 1, 0}, {0, 0, 2}, {1, 0, 0}},
                       Tensor::zeros({0, 3}), {1, 2, 3});
}

/// The points of both types satisfy random constraints that a random point satisfies.
void points_satisfy_the_constraints() {
    Rng rng(11);
    for (int trial = 0; trial < 20; ++trial) {
        const std::vector<double> A = rng.uniform(3, -1.0, 1.0);
        const std::vector<double> a = rng.uniform(3, -0.5, 0.5);
        const double b = A[0] * a[0] * a[1] + A[1] * a[2] * a[2] + A[2] * a[0];
        const ConPolyZono S = aux_set(A, b);
        for (const char *type : {"standard", "extreme"}) {
            const Tensor P = S.rand_point(10, type, rng);
            const std::vector<double> x = P.data();
            bool ok = P.shape()[0] == 10;
            for (std::size_t k = 0; ok && k < x.size(); k += 3) {
                const double h =
                    A[0] * x[k] * x[k + 1] + A[1] * x[k + 2] * x[k + 2] + A[2] * x[k] - b;
                ok = std::abs(h) <= 1e-8 && std::abs(x[k]) <= 1 && std::abs(x[k + 1]) <= 1 &&
                     std::abs(x[k + 2]) <= 1;
            }
            check(ok, std::string(type) + " points satisfy the constraints");
        }
    }
}

/// On the unit circle x0^2 + x1^2 = 1 the extreme points have norm 1 and spread around it.
void extreme_points_of_a_circle() {
    const ConPolyZono S(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}), {{1, 0}, {0, 1}},
                        Tensor({{1.0, 1.0}}), Tensor({1.0}), {{2, 0}, {0, 2}},
                        Tensor::zeros({0, 2}), {1, 2});
    Rng rng(5);
    const std::vector<double> x = S.rand_point(30, "extreme", rng).data();
    double lo = 0, hi = 0;
    bool on = x.size() == 60;
    for (std::size_t k = 0; k < x.size(); k += 2) {
        on = on && std::abs(x[k] * x[k] + x[k + 1] * x[k + 1] - 1) <= 1e-8;
        lo = std::min(lo, x[k]);
        hi = std::max(hi, x[k]);
    }
    check(on && lo < -0.8 && hi > 0.8, "extreme points of the circle");
}

/// A set without feasible factors gives no point; an unknown type is refused.
void edge_cases() {
    ChecksScope off(false);
    Rng rng(2);
    const ConPolyZono empty = aux_set({0.1, 0.1, 0.1}, 5.0);
    check(empty.rand_point(3, rng).shape()[0] == 0, "no points of an empty set");
    check(test::raises([&] { (void)aux_set({1, 1, 1}, 0).rand_point(3, "gaussian", rng); },
                       Error::not_supported),
          "an unknown type");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    points_satisfy_the_constraints();
    extreme_points_of_a_circle();
    edge_cases();
    return test::finish("con_poly_zono rand_point");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
