// test_zonotope_reduce_redistribute - Zonotope reduce_redistribute: removed generators join kept
//
// The stated property on random zonotopes: the result holds the zonotope, keeps the center and has
// at most order * n generators. Few generators stay.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceRedistribute.m
// PROPERTY: contSet/@zonotope/private/priv_reduceRedistribute.m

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
        check(close(Z.reduce_redistribute(3).generators(), Z.generators()),
              b + ": few generators stay");
        check(Z.reduce_redistribute(1).nr_generators() == 2, b + ": two generators");
        // an order below 1 is refused
        check(test::raises(
                  [&] { Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_redistribute(0); },
                  Error::wrong_value),
              b + ": order");
        // the stated property on random zonotopes
        Rng rng(2026);
        test::check_reduction(
            "redistribute", rng,
            [](const Zonotope &Y, int order) { return Y.reduce_redistribute(order); },
            [](int order, int64_t n) { return order * n; });
    });
    ChecksScope off(false);
    check(Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_redistribute(1).nr_generators() ==
              1,
          ".reduce_redistribute(1): valid with the checks off");
    return test::finish("zonotope reduce_redistribute");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
