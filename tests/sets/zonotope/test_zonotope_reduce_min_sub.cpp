// test_zonotope_reduce_min_sub - Zonotope reduce_min_sub: one generator removed, n others rescaled
//
// Hand case: of three planar generators, the first of equal choices removes the first and doubles
// the other two. Every method gives a zonotope that holds the original, has the order asked for,
// keeps the center; minVolume gives no larger volume than TSF.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Ngoc Toan Nguyen, Sebastian Sigl
// CORA: contSet/@zonotope/private/priv_minSubZonotope.m
// PROPERTY: contSet/@zonotope/private/priv_minSubZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "reduce_testing.h"
#include "testing.h"

#include <cmath>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Zonotope Z(Tensor({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}));
        const auto [R, volume] = Z.reduce_min_sub("TSF");
        check(close(R.generators(), Tensor({{0.0, 2.0}, {2.0, 2.0}}), 1e-12),
              b + ": the removal by TSF");
        check(!volume, b + ": no volume for TSF");
        const auto [V, vol] = Z.reduce_min_sub("minVolume");
        check(vol && std::abs(*vol - 16.0) < 1e-9, b + ": the volume of the result");
        check(test::raises([&] { Z.reduce_min_sub("other"); }, Error::wrong_value), b + ": method");
        check(test::raises(
                  [&] {
                      Zonotope(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}))
                          .reduce_min_sub("TSF");
                  },
                  Error::wrong_value),
              b + ": no generator to remove");
        // the stated property on random zonotopes
        Rng rng(2026);
        // every method: one removal, a lower order, order 1
        const Zonotope Y = Zonotope::generate_random(rng, 3, std::nullopt, 7);
        for (const std::string m :
             {"minVolume", "VSF", "TSF", "shortestGenVol", "shortestGenTSF", "scalingDet"}) {
            const Zonotope one = Y.reduce_min_sub(m).first;
            check(test::encloses(rng, Y, one) && one.nr_generators() == 6 &&
                      close(one.center(), Y.center()),
                  b + ": " + m + " removes one generator");
            const Zonotope two = Y.reduce_min_sub(m, 2.0).first;
            // the lower order
            check(test::encloses(rng, Y, two) && two.nr_generators() == 6,
                  b + ": " + m + " to order 2");
            // order 1: n generators
            const Zonotope order1 = Y.reduce_min_sub(m, 1.0).first;
            check(test::encloses(rng, Y, order1) && order1.nr_generators() == 3,
                  b + ": " + m + " to order 1");
        }
        check(Y.reduce_min_sub("minVolume").first.volume().item() <=
                  Y.reduce_min_sub("TSF").first.volume().item() * (1 + 1e-9),
              b + ": minVolume is no larger than TSF");
    });
    ChecksScope off(false);
    check(Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}}))
                  .reduce_min_sub("TSF")
                  .first.nr_generators() == 1,
          "reduce_min_sub: valid with the checks off");
    return test::finish("zonotope reduce_min_sub");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
