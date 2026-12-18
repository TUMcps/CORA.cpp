// test_zonotope_reduce_valero - Zonotope reduce_valero: the shortest generators are absorbed
//
// Dependent generators fall back to Girard's method. The stated property on random zonotopes: the
// result holds the zonotope, keeps the center and has at most order * n generators. Few generators
// stay.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Carlos Valero
// CORA: contSet/@zonotope/private/priv_reduceValero.m
// PROPERTY: contSet/@zonotope/private/priv_reduceValero.m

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
        check(close(Z.reduce_valero(3).generators(), Z.generators()), b + ": few generators stay");
        const Zonotope flat(
            Tensor({0.0, 0.0, 0.0}),
            Tensor({{1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.1, 0.0, 0.0}}));
        check(close(flat.reduce_valero(1).generators(), flat.reduce(1).generators(), 1e-12),
              b + ": dependent generators");
        // an order below 1 is refused
        check(
            test::raises([&] { Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_valero(0); },
                         Error::wrong_value),
            b + ": order");
        // the stated property on random zonotopes
        Rng rng(2026);
        test::check_reduction(
            "valero", rng, [](const Zonotope &Y, int order) { return Y.reduce_valero(order); },
            [](int order, int64_t n) { return order * n; });
    });
    ChecksScope off(false);
    check(Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_valero(1).nr_generators() == 1,
          ".reduce_valero(1): valid with the checks off");
    return test::finish("zonotope reduce_valero");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
