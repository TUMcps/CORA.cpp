// test_taylm_from_zonotope_property - the models of a zonotope are its points, with the dependency
//
// On seeded random zonotopes, the model of coordinate i evaluated at the factors a in [-1, 1]^p
// is the coordinate i of the point c + G a, to rounding, with no remainder; its bounds are the
// range of the coordinate of the zonotope (the box), every sampled point of the zonotope lies in
// the bounds of its coordinates, and the models share their variables: the difference of two
// coordinates of a zonotope whose coordinates are equal is exactly 0, not an interval.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: contSet/@zonotope/taylm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The value of the polynomial part of a model at the variables a.
double value(const Taylm &t, const std::vector<double> &a) {
    double v = 0;
    for (const auto &[monomial, coefficient] : t.get_coef()) {
        double term = coefficient;
        for (size_t k = 0; k < monomial.size(); ++k) {
            term *= std::pow(a[k], monomial[k]);
        }
        v += term;
    }
    return v;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    for (int rep = 0; rep < 12; ++rep) {
        const int64_t n = 1 + rep % 4, p = 1 + rep % 5;
        const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, p);
        const std::vector<Taylm> x = Taylm::from_zonotope(Z);
        const int64_t m = Z.nr_generators();
        // 1. the models are the coordinates, over the variables of the generators
        check(int64_t(x.size()) == n && x[0].num_vars() == m, "one model per coordinate");
        const std::vector<double> c = Z.center().data();
        const std::vector<double> G = Z.generators().matrix_transpose().data(); // (n, m)
        const Interval box = Z.interval();
        const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
        bool values = true, enclosed = true, tight = true;
        for (int64_t i = 0; i < n; ++i) {
            const auto b = x[size_t(i)].bounds();
            tight = tight && std::abs(b[0] - lo[size_t(i)]) < 1e-9 &&
                    std::abs(b[1] - hi[size_t(i)]) < 1e-9 && x[size_t(i)].remainder()[0] == 0.0 &&
                    x[size_t(i)].remainder()[1] == 0.0;
        }
        // 2. the polynomial at the factors is the point; the sampled points are in the bounds
        for (int s = 0; s < 30; ++s) {
            const std::vector<double> a = rng.uniform(size_t(m), -1.0, 1.0);
            for (int64_t i = 0; i < n; ++i) {
                double point = c[size_t(i)];
                for (int64_t j = 0; j < m; ++j) {
                    point += G[size_t(i * m + j)] * a[size_t(j)];
                }
                values = values && std::abs(value(x[size_t(i)], a) - point) < 1e-12;
                const auto b = x[size_t(i)].bounds();
                enclosed = enclosed && point >= b[0] - 1e-12 && point <= b[1] + 1e-12;
            }
        }
        check(values, "the model at the factors is the point of the zonotope");
        check(enclosed, "the bounds of the models hold the points of the zonotope");
        check(tight, "the bounds are the box of the zonotope and there is no remainder");
    }
    // 3. the variables are shared: two equal coordinates cancel
    const Zonotope same(Tensor::from_data({0.5, 0.5}, {2}),
                        Tensor::from_data({1.0, 1.0, -2.0, -2.0}, {2, 2}));
    const std::vector<Taylm> y = Taylm::from_zonotope(same);
    const auto d = (y[0] - y[1]).bounds();
    check(d[0] == 0.0 && d[1] == 0.0, "the difference of equal coordinates is exactly 0");
    // 4. wrong arguments are refused; with the checks off a valid call still works
    check(
        test::raises(
            [] { Taylm::from_zonotope(Zonotope(Tensor::zeros({3, 2}), Tensor::ones({3, 1, 2}))); },
            Error::wrong_value),
        "from_zonotope: a batch of zonotopes");
    check(test::raises([&] { Taylm::from_zonotope(same, 0); }, Error::wrong_value),
          "from_zonotope: the order");
    ChecksScope off(false);
    check(Taylm::from_zonotope(same).size() == 2, "from_zonotope: valid with the checks off");
    return test::finish("taylm from_zonotope property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
