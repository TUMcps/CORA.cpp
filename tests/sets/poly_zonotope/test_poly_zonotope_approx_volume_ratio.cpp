// test_poly_zonotope_approx_volume_ratio - PolyZonotope approx_volume_ratio: enclosure ratios
//
// A set whose independent box equals the dependent box has the ratio 1; no independent part
// gives 0, no dependent part infinity; pca is nonnegative.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/approxVolumeRatio.m
// PROPERTY: contSet/@polyZonotope/approxVolumeRatio.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "poly_zonotope_testing.h"
#include "testing.h"

#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Tensor I2 = Tensor::from_data({1.0, 0.0, 0.0, 1.0}, {2, 2});
        const PolyZonotope P(test::vec({0.0, 0.0}), I2, I2, {{1, 0}, {0, 1}}, {1, 2});
        check(test::close(P.approx_volume_ratio(), 1.0, 1e-12), b + ": equal boxes");
        check(test::close(P.approx_volume_ratio("pca"), 1.0, 1e-12), b + ": pca too");
        // no independent part, then no dependent part
        const PolyZonotope D(test::vec({0.0, 0.0}), I2, Tensor::zeros({0, 2}), {{1, 0}, {0, 1}},
                             {1, 2});
        check(D.approx_volume_ratio() == 0.0, b + ": no independent part");
        Rng rng(4);
        const PolyZonotope R = test::random_poly(rng, 3);
        check(R.approx_volume_ratio() > 0.0 && R.approx_volume_ratio("pca") > 0.0,
              b + ": a random set");
        const PolyZonotope Z(test::vec({0.0, 0.0}), Tensor::zeros({0, 2}), I2, {}, {});
        check(std::isinf(Z.approx_volume_ratio()), b + ": no dependent part");
        check(test::raises([&] { P.approx_volume_ratio("x"); }, Error::wrong_value),
              b + ": an unknown method");
    });
    const PolyZonotope P = test::sample_poly();
    ChecksScope off(false);
    check(P.approx_volume_ratio() >= 0.0, "approx_volume_ratio: checks off");
    return test::finish("poly_zonotope approx_volume_ratio");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
