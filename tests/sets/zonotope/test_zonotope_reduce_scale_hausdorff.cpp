// test_zonotope_reduce_scale_hausdorff - Girard's template scaled to the least Hausdorff distance
//
// The result holds the zonotope, and the distance bound holds (the support function of the result
// is at most that of the zonotope plus the distance).

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/private/priv_reduceScaleHausdorff.m
// PROPERTY: contSet/@zonotope/private/priv_reduceScaleHausdorff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "reduce_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Zonotope Z =
            Zonotope(Tensor({0.0, 0.0}),
                     Tensor({{3.0, 0.0}, {0.0, 2.0}, {0.1, 0.1}, {0.2, -0.1}, {0.05, 0.0}}));
        check(close(Z.reduce_scale_hausdorff(3).first.generators(), Z.generators()),
              b + ": few generators stay");
        // an order below 1 is refused
        check(
            test::raises(
                [&] { Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_scale_hausdorff(0); },
                Error::wrong_value),
            b + ": order");
        // a batch of zonotopes is refused
        const Zonotope batch(
            Tensor::from_data({0.0, 0.0, 1.0, 1.0}, {2, 2}),
            Tensor::from_data({1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0}, {2, 2, 2}));
        check(test::raises([&] { batch.reduce_scale_hausdorff(1); }, Error::not_supported),
              b + ": a batch");
        // the stated property on random zonotopes
        Rng rng(2026);
        // the bound on the distance holds in sampled directions
        for (int k = 0; k < 10; ++k) {
            const Zonotope Y = Zonotope::generate_random(rng, 3, std::nullopt, 8);
            const auto [R, distance] = Y.reduce_scale_hausdorff(1);
            check(test::encloses(rng, Y, R) && close(R.center(), Y.center()) &&
                      R.nr_generators() <= 3,
                  b + ": holds the zonotope");
            bool within = distance >= 0;
            for (int64_t i = 0; i < 3; ++i) {
                std::vector<double> e(3, 0.0);
                e[std::size_t(i)] = 1.0;
                const Tensor dir = Tensor::from_data(e, {3});
                within = within && R.support_function(dir).item() <=
                                       Y.support_function(dir).item() + distance + 1e-7;
            }
            check(within, b + ": the distance bound");
            // checked, the template and the distance are wider by about 2^-40 of its size
            const auto reduced = [&](const std::string &setting) {
                const LinProgCheckScope scope(setting);
                return Y.reduce_scale_hausdorff(1);
            };
            const auto [wide, wide_distance] = reduced("on");
            const auto [best, best_distance] = reduced("off");
            const double reach = best.generators().abs().sum().item();
            const LinProgCheckScope checked("on");
            check(wide.contains(Y, "approx") && close(wide.generators(), best.generators()),
                  b + ": checked, proved to contain the zonotope");
            check(best_distance < wide_distance && wide_distance <= best_distance + 0x1p-38 * reach,
                  b + ": unchecked, the distance of the program");
        }
    });
    ChecksScope off(false);
    check(Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}}))
                  .reduce_scale_hausdorff(1)
                  .first.nr_generators() == 1,
          ".reduce_scale_hausdorff(1).first: valid with the checks off");
    return test::finish("zonotope reduce_scale_hausdorff");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
