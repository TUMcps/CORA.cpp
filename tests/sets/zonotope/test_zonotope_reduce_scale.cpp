// test_zonotope_reduce_scale - Zonotope reduce_scale: Girard's template scaled to the least length
//
// The stated property on random zonotopes: the result holds the zonotope, keeps the center and has
// at most order * n generators. Its generators are the template's, scaled.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/private/priv_reduceScale.m
// PROPERTY: contSet/@zonotope/private/priv_reduceScale.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "reduce_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>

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
        check(close(Z.reduce_scale(3).generators(), Z.generators()), b + ": few generators stay");
        const Zonotope R = Z.reduce_scale(1), T = Z.reduce(1);
        check(R.nr_generators() == T.nr_generators() &&
                  R.generators().abs().sum().item() <=
                      T.generators().abs().sum().item() * (1 + 1e-9) + 1e-9,
              b + ": not longer than the template");
        // an order below 1 is refused
        check(test::raises([&] { Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_scale(0); },
                           Error::wrong_value),
              b + ": order");
        // the stated property on random zonotopes
        Rng rng(2026);
        test::check_reduction(
            "scale", rng, [](const Zonotope &Y, int order) { return Y.reduce_scale(order); },
            [](int order, int64_t n) { return order * n; });
    });
    ChecksScope off(false);
    check(Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_scale(1).nr_generators() == 1,
          ".reduce_scale(1): valid with the checks off");
    return test::finish("zonotope reduce_scale");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
