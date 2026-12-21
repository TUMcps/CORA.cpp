// test_poly_zonotope_is_intersecting_property - a false verdict is certain
//
// is_intersecting answers false only if the polytope misses the set. On seeded random polynomial
// zonotopes and random halfspaces and hyperplanes through the exact points of the set (factors
// sampled, the point evaluated by the polynomial): a halfspace or a hyperplane that holds a
// sampled point is reported as met, so a false verdict never contradicts a point of the set; a
// halfspace below the range of the box of the set, or a hyperplane beyond it, is reported as
// missed, and one above the range is met.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: contSet/@polyZonotope/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "poly_zonotope_testing.h" // IWYU pragma: keep
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A point of P at random factors.
std::vector<double> random_point(const PolyZonotope &P, Rng &rng) {
    std::map<int64_t, double> alpha;
    for (const int64_t id : P.ids()) {
        alpha[id] = rng.uniform(-1.0, 1.0);
    }
    return test::point(P, alpha,
                       rng.uniform(size_t(P.independent_generators().shape()[0]), -1.0, 1.0));
}

double dot(const std::vector<double> &a, const std::vector<double> &x) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        s += a[i] * x[i];
    }
    return s;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    for (int rep = 0; rep < 16; ++rep) {
        const int64_t n = 2 + rep % 3;
        const PolyZonotope P = test::random_poly(rng, n);
        const Interval box = P.zonotope().interval();
        const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
        const std::vector<double> a = test::random_direction(rng, int(n));
        const Tensor A = Tensor::from_data(a, {1, n});
        // 1. the values of a'x over sampled points of the set
        double smallest = 1e300, largest = -1e300;
        std::vector<std::vector<double>> points;
        for (int s = 0; s < 60; ++s) {
            points.push_back(random_point(P, rng));
            smallest = std::min(smallest, dot(a, points.back()));
            largest = std::max(largest, dot(a, points.back()));
        }
        // 2. a halfspace that holds a sampled point is met: false would contradict the point
        for (const double slack : {0.0, 0.1, 1.0}) {
            const Polytope halfspace(A, Tensor::from_data({smallest + slack}, {1}));
            check(P.is_intersecting(halfspace), "a halfspace that holds a sampled point is met");
        }
        // 3. a hyperplane through a sampled point is met
        for (int s = 0; s < 3; ++s) {
            const Polytope plane(Tensor::zeros({0, n}), Tensor::zeros({0}), A,
                                 Tensor::from_data({dot(a, points[size_t(s)])}, {1}));
            check(P.is_intersecting(plane), "a hyperplane through a sampled point is met");
        }
        // 4. a halfspace below the range of the box of the set is missed, above it is met
        double low = 0, high = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            low += std::min(a[i] * lo[i], a[i] * hi[i]);
            high += std::max(a[i] * lo[i], a[i] * hi[i]);
        }
        const double span = high - low;
        const Polytope below(A, Tensor::from_data({low - 0.01 * span - 1e-3}, {1}));
        check(smallest >= low - 1e-9 && !P.is_intersecting(below),
              "a halfspace below the range of the set is missed");
        const Polytope above(A, Tensor::from_data({high + 0.01}, {1}));
        check(P.is_intersecting(above), "a halfspace above the range of the set is met");
        // 5. a hyperplane beyond the range is missed by more than the tolerance
        const Polytope far(Tensor::zeros({0, n}), Tensor::zeros({0}), A,
                           Tensor::from_data({high + 0.1 * span + 1.0}, {1}));
        check(largest <= high + 1e-9 && !P.is_intersecting(far),
              "a hyperplane beyond the range of the set is missed");
    }
    return test::finish("poly_zonotope is_intersecting property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
