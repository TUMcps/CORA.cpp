// test_zonotope_reduce_meth_a - Zonotope reduce_meth_a: the box of the least volume directions
//
// Hand case: axis-aligned generators give the box of the axes. The stated property on random
// zonotopes: the result holds the zonotope, keeps the center and has at most order * n generators.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceMethA.m
// CORA: contSet/@zonotope/private/priv_reorderingFilter.m
// PROPERTY: contSet/@zonotope/private/priv_reduceMethA.m
// PROPERTY: contSet/@zonotope/private/priv_reorderingFilter.m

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
            Zonotope(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.1, 0.0}, {0.0, 0.1}}));
        check(close(Z.reduce_meth_a(1).generators(), Tensor({{1.1, 0.0}, {0.0, 1.1}}), 1e-12),
              b + ": the box of the axes");
        check(close(Z.reduce_meth_a(2).generators(), Z.generators()), b + ": few generators stay");
        // an order below 1 is refused
        check(
            test::raises([&] { Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_meth_a(0); },
                         Error::wrong_value),
            b + ": order");
        // the stated property on random zonotopes
        Rng rng(2026);
        test::check_reduction(
            "methA", rng, [](const Zonotope &Y, int order) { return Y.reduce_meth_a(order); },
            [](int order, int64_t n) { return order * n; });
    });
    ChecksScope off(false);
    check(Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_meth_a(1).nr_generators() == 1,
          ".reduce_meth_a(1): valid with the checks off");
    return test::finish("zonotope reduce_meth_a");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
