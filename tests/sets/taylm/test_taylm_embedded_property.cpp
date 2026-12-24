// test_taylm_embedded_property - the models of a state and an input share one set of variables
//
// A Taylor model over more variables is the same function: the models of from_zonotope_and_box
// are those of the zonotope with room after their variables and those of the box with room before
// theirs (the embedding). On seeded random sets, every model has the generators' and the input's
// variables, takes the value c + G a of the zonotope and mid + rad b of the box at every point
// whatever the other variables are, and a product and a sum of both hold the exact value of the
// same expression at the point.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/taylm/embedded
// PROPERTY: coracpp/taylm/from_sets

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/taylm/taylm_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(25);
    const int64_t n = 2, m = 3, g = 3;
    for (int rep = 0; rep < 8; ++rep) {
        const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, g);
        const std::vector<double> lo = rng.uniform(size_t(m), -1.0, 0.0),
                                  width = rng.uniform(size_t(m), 0.1, 1.0);
        std::vector<double> hi(lo);
        for (size_t j = 0; j < hi.size(); ++j) {
            hi[j] += width[j];
        }
        const Interval U(Tensor::from_data(lo, {m}), Tensor::from_data(hi, {m}));
        const std::vector<Taylm> T = Taylm::from_zonotope_and_box(Z, U);
        check(int64_t(T.size()) == n + m, "one model per coordinate of the state and the input");
        bool shapes = true;
        for (const Taylm &t : T) {
            shapes = shapes && t.num_vars() == g + m;
        }
        check(shapes, "every model has one variable per generator and per input");
        // the value at (a, b) is that of the zonotope's and the box's coordinate, whatever the rest
        const std::vector<double> c = Z.center().data(), G = Z.generators().data();
        bool values = true;
        for (int s = 0; s < 20; ++s) {
            const std::vector<double> ab = rng.uniform(size_t(g + m), -1.0, 1.0);
            for (int64_t i = 0; i < n; ++i) {
                double x = c[size_t(i)];
                for (int64_t k = 0; k < g; ++k) {
                    x += G[size_t(k * n + i)] * ab[size_t(k)];
                }
                values = values && std::abs(test::taylm_value(T[size_t(i)], ab) - x) < 1e-12;
            }
            for (int64_t j = 0; j < m; ++j) {
                const double u = 0.5 * (lo[size_t(j)] + hi[size_t(j)]) +
                                 0.5 * (hi[size_t(j)] - lo[size_t(j)]) * ab[size_t(g + j)];
                values = values && std::abs(test::taylm_value(T[size_t(n + j)], ab) - u) < 1e-12;
            }
        }
        check(values, "the models take the values of the zonotope and the box at every point");
        // an expression of the state and the input: the exact value is in the model of it
        const Taylm F = T[0].times(T[n]).plus(T[1].power(2)).plus(T[n + 1].times(T[n + 2]));
        bool holds = true;
        for (int s = 0; s < 30; ++s) {
            const std::vector<double> ab = rng.uniform(size_t(g + m), -1.0, 1.0);
            const auto coordinate = [&](int64_t k) { return test::taylm_value(T[size_t(k)], ab); };
            const double exact = coordinate(0) * coordinate(n) + coordinate(1) * coordinate(1) +
                                 coordinate(n + 1) * coordinate(n + 2),
                         p = test::taylm_value(F, ab);
            holds = holds && exact >= p + F.remainder()[0] - 1e-9 &&
                    exact <= p + F.remainder()[1] + 1e-9;
        }
        check(holds, "the model of an expression holds its exact value");
    }
    // an input box with an infinite bound is refused, and with the checks off the call still runs
    const Zonotope Z(Tensor::from_data({0.0, 0.0}, {2}),
                     Tensor::from_data({0.1, 0.0, 0.0, 0.1}, {2, 2}));
    const Interval unbounded(Tensor::from_data({0.0}, {1}), Tensor::from_data({1e308 * 10}, {1}));
    check(test::raises([&] { Taylm::from_zonotope_and_box(Z, unbounded); }, Error::wrong_value),
          "an unbounded input box is refused");
    ChecksScope off(false);
    check(Taylm::from_zonotope_and_box(
              Z, Interval(Tensor::from_data({0.0}, {1}), Tensor::from_data({1.0}, {1})))
                  .size() == 3,
          "valid with the checks off");
    return test::finish("taylm embedded property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
