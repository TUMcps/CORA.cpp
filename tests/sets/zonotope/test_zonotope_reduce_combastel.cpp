// test_zonotope_reduce_combastel - Zonotope reduce_combastel: the shortest generators become a box
//
// Hand case: five generators of order 2 keep the two longest and box the other three. The stated
// property on random zonotopes: the result holds the zonotope, keeps the center and has at most
// order * n generators.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceCombastel.m
// PROPERTY: contSet/@zonotope/private/priv_reduceCombastel.m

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
        const Zonotope R = Z.reduce_combastel(2);
        check(
            close(R.generators(), Tensor({{3.0, 0.0}, {0.0, 2.0}, {0.35, 0.0}, {0.0, 0.2}}), 1e-12),
            b + ": the box of the three shortest");
        check(close(Z.reduce_combastel(3).generators(), Z.generators()),
              b + ": few generators stay");
        check(test::raises([&] { Z.reduce_combastel(0); }, Error::wrong_value), b + ": order");
        // the stated property on random zonotopes
        Rng rng(2026);
        test::check_reduction(
            "combastel", rng,
            [](const Zonotope &Y, int order) { return Y.reduce_combastel(order); },
            [](int order, int64_t n) { return order * n; });
    });
    ChecksScope off(false);
    check(Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_combastel(1).nr_generators() == 1,
          ".reduce_combastel(1): valid with the checks off");
    return test::finish("zonotope reduce_combastel");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
