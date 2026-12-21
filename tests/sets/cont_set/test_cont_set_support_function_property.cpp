// test_cont_set_support_function_property - the support function bounds the set and is sublinear
//
// For seeded random sets of every class with a support function (zonotope, interval, ellipsoid,
// capsule, polytope, polynomial zonotope), the value along a direction d is an upper bound of
// d'x at every sampled point x of the set; it is positively homogeneous, rho(a d) = a rho(d), and
// subadditive, rho(d + e) <= rho(d) + rho(e). For the zonotope and the interval it is the closed
// form, c'd + sum |g'd| and sum max(d lo, d hi), to rounding. A direction of the wrong dimension
// is refused whichever class answers.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: contSet/@contSet/supportFunc.m
// PROPERTY: contSet/@contSet/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/poly_zonotope/poly_zonotope_testing.h" // IWYU pragma: keep
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sets of dimension n, one per class, drawn from the generator.
std::vector<Set> random_sets(Rng &rng, int64_t n) {
    const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, 4);
    return {Set(Z),
            Set(Interval::generate_random(rng, n)),
            Set(Ellipsoid::generate_random(rng, n)),
            Set(Capsule::generate_random(rng, n)),
            Set(Polytope(Z)),
            Set(test::random_poly(rng, n))};
}

/// The largest d'x over the rows x of the points (N, n).
double largest_inner_product(const Tensor &points, const std::vector<double> &d) {
    const std::vector<double> x = points.data();
    const size_t n = d.size();
    double best = -1e300;
    for (size_t r = 0; r < x.size() / n; ++r) {
        double s = 0;
        for (size_t i = 0; i < n; ++i) {
            s += d[i] * x[r * n + i];
        }
        best = std::max(best, s);
    }
    return best;
}

std::vector<double> scaled(const std::vector<double> &d, double a) {
    std::vector<double> out(d);
    for (double &v : out) {
        v *= a;
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    for (int rep = 0; rep < 6; ++rep) {
        const int64_t n = 1 + rep % 4;
        for (const Set &S : random_sets(rng, n)) {
            const std::string w = S.class_name() + " (n = " + std::to_string(n) + "): ";
            const Tensor points = S->rand_point(80, rng);
            for (int k = 0; k < 6; ++k) {
                // 1. the bound: no sampled point is beyond the support function
                const std::vector<double> d = test::random_direction(rng, int(n)),
                                          e = test::random_direction(rng, int(n));
                const double rho = test::support(S, d), tol = 1e-8 * (1 + std::abs(rho));
                check(largest_inner_product(points, d) <= rho + tol,
                      w + "a point of the set is beyond the support function");
                // 2. positively homogeneous
                const double a = 0.25 + 3 * double(k);
                check(std::abs(test::support(S, scaled(d, a)) - a * rho) <=
                          1e-8 * a * (1 + std::abs(rho)),
                      w + "rho(a d) = a rho(d)");
                // 3. subadditive
                std::vector<double> sum(d);
                for (size_t i = 0; i < sum.size(); ++i) {
                    sum[i] += e[i];
                }
                const double re = test::support(S, e);
                check(test::support(S, sum) <= rho + re + 1e-8 * (1 + std::abs(rho) + std::abs(re)),
                      w + "rho(d + e) <= rho(d) + rho(e)");
            }
            // 4. a direction of the wrong dimension is refused
            check(test::raises(
                      [&] {
                          S->support_function(test::vec(std::vector<double>(size_t(n + 1), 1.0)));
                      },
                      Error::dimension_mismatch),
                  w + "a direction of the wrong dimension");
        }
        // 5. the closed forms of the zonotope and of the interval
        const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, 5);
        const Interval I = Interval::generate_random(rng, n);
        for (int k = 0; k < 6; ++k) {
            const std::vector<double> d = test::random_direction(rng, int(n));
            const std::vector<double> c = Z.center().data(),
                                      G = Z.generators().data(); // (m, n)
            double rho = 0;
            for (size_t i = 0; i < size_t(n); ++i) {
                rho += c[i] * d[i];
            }
            for (size_t j = 0; j < size_t(Z.nr_generators()); ++j) {
                double s = 0;
                for (size_t i = 0; i < size_t(n); ++i) {
                    s += G[j * size_t(n) + i] * d[i];
                }
                rho += std::abs(s);
            }
            check(std::abs(test::support(Z, d) - rho) <= 1e-9 * (1 + std::abs(rho)),
                  "zonotope: c'd + sum |g'd|");
            const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
            double box = 0;
            for (size_t i = 0; i < size_t(n); ++i) {
                box += std::max(d[i] * lo[i], d[i] * hi[i]);
            }
            check(std::abs(test::support(I, d) - box) <= 1e-9 * (1 + std::abs(box)),
                  "interval: sum max(d lo, d hi)");
        }
    }
    return test::finish("cont_set support_function property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
