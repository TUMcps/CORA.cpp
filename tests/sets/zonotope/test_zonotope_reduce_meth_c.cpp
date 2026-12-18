// test_zonotope_reduce_meth_c - Zonotope reduce_meth_c: Method A on the normalized generators
//
// Hand case: axis-aligned generators. A filter length below n is refused. The stated property on
// random zonotopes: the result holds the zonotope, keeps the center and has at most order * n
// generators.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceMethC.m
// PROPERTY: contSet/@zonotope/private/priv_reduceMethC.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "reduce_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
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
        check(close(Z.reduce_meth_c(1).generators(), Tensor({{1.1, 0.0}, {0.0, 1.1}}), 1e-12),
              b + ": the box of the axes");
        check(test::raises([&] { Z.reduce_meth_c(1, 1); }, Error::wrong_value),
              b + ": filter length");
        // the stated property on random zonotopes
        Rng rng(2026);
        test::check_reduction(
            "methC", rng, [](const Zonotope &Y, int order) { return Y.reduce_meth_c(order); },
            [](int order, int64_t n) { return order * n; });
        Rng rng2(8);
        test::check_reduction(
            "methC, short filters", rng2,
            [](const Zonotope &Y, int order) {
                return Y.reduce_meth_c(order, int(Y.dim()) + 1, 2);
            },
            [](int order, int64_t n) { return order * n; });
    });
    ChecksScope off(false);
    check(Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_meth_c(1).nr_generators() == 1,
          ".reduce_meth_c(1): valid with the checks off");
    return test::finish("zonotope reduce_meth_c");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
