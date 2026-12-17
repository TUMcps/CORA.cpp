// test_zonotope_volume_ratio - Zonotope volume_ratio: polytope volume over zonotope volume
//
// The unit square in a box of side 4 gives the ratio 2 (the root of 16 / 4), also for projections
// onto one coordinate; the ratio of a set to itself is 1. Wrong dimensions and dims are refused.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/volumeRatio.m
// PROPERTY: contSet/@zonotope/volumeRatio.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Zonotope Z(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
        const Polytope big(Interval(Tensor({-2.0, -2.0}), Tensor({2.0, 2.0})));
        check(std::abs(Z.volume_ratio(big) - 2.0) < 1e-9, b + ": the root of 16 / 4");
        check(std::abs(Z.volume_ratio(big, 1) - 2.0) < 1e-9, b + ": one coordinate");
        check(std::abs(Z.volume_ratio(Polytope(Z.interval())) - 1.0) < 1e-9, b + ": itself");
        // a 3-dimensional zonotope: the mean over the two pairs of neighbouring coordinates
        const Zonotope Y(Tensor({0.0, 0.0, 0.0}),
                         Tensor({{1.0, 0.0, 0.0}, {0.0, 2.0, 0.0}, {0.0, 0.0, 3.0}}));
        const Polytope box(Interval(Tensor({-2.0, -4.0, -6.0}), Tensor({2.0, 4.0, 6.0})));
        check(std::abs(Y.volume_ratio(box, 2) - 2.0) < 1e-9, b + ": the pairs of coordinates");
        // a box of k times the half-widths of a box-shaped zonotope: every projection has ratio k
        Rng rng(2026);
        // random scalings
        for (int run = 0; run < 10; ++run) {
            std::vector<double> a(4), k(1);
            rng.uniform(a.data(), a.size(), 0.5, 3.0);
            rng.uniform(k.data(), 1, 1.0, 4.0);
            // the zonotope and the polytope k times larger
            std::vector<double> g(16, 0.0), lo(4), hi(4);
            for (std::size_t i = 0; i < 4; ++i) {
                g[i * 4 + i] = a[i];
                lo[i] = -k[0] * a[i];
                hi[i] = k[0] * a[i];
            }
            // both ratios equal k
            const Zonotope X(Tensor::zeros({4}), Tensor::from_data(g, {4, 4}));
            const Polytope Pk(Interval(Tensor::from_data(lo, {4}), Tensor::from_data(hi, {4})));
            check(std::abs(X.volume_ratio(Pk) - k[0]) < 1e-9 * k[0], b + ": the scale of a box");
            check(std::abs(X.volume_ratio(Pk, 2) - k[0]) < 1e-9 * k[0],
                  b + ": the scale of the pairs");
        }
        check(test::raises([&] { Z.volume_ratio(big, 3); }, Error::wrong_value), b + ": dims");
        check(test::raises([&] { Y.volume_ratio(big); }, Error::dimension_mismatch),
              b + ": dimension");
    });
    ChecksScope off(false);
    const Zonotope Z(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    check(std::abs(Z.volume_ratio(Polytope(Z.interval())) - 1.0) < 1e-9,
          "volume_ratio: valid with the checks off");
    return test::finish("zonotope volume_ratio");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
