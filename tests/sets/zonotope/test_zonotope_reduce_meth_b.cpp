// test_zonotope_reduce_meth_b - Zonotope reduce_meth_b: the same among the longest generators
//
// Hand case: axis-aligned generators and a filter length of three. A filter length below n is
// refused. The stated property on random zonotopes: the result holds the zonotope, keeps the center
// and has at most order * n generators.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceMethB.m
// PROPERTY: contSet/@zonotope/private/priv_reduceMethB.m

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
        check(close(Z.reduce_meth_b(1, 3).generators(), Tensor({{1.1, 0.0}, {0.0, 1.1}}), 1e-12),
              b + ": the box of the axes");
        check(test::raises([&] { Z.reduce_meth_b(1, 1); }, Error::wrong_value),
              b + ": filter length");
        // a batch of zonotopes is refused
        const Zonotope batch(
            Tensor::from_data({0.0, 0.0, 1.0, 1.0}, {2, 2}),
            Tensor::from_data({1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0}, {2, 2, 2}));
        check(test::raises([&] { batch.reduce_meth_b(1); }, Error::not_supported), b + ": a batch");
        check(test::raises([&] { Z.reduce_meth_b(0); }, Error::wrong_value), b + ": order 0");
        // a zonotope of at most the order stays itself: the same generators
        check(close(Z.reduce_meth_b(4).generators(), Z.generators(), 0), b + ": nothing to reduce");
        // the stated property on random zonotopes
        Rng rng(2026);
        test::check_reduction(
            "methB", rng, [](const Zonotope &Y, int order) { return Y.reduce_meth_b(order); },
            [](int order, int64_t n) { return order * n; });
        Rng rng2(7);
        test::check_reduction(
            "methB, filter length n", rng2,
            [](const Zonotope &Y, int order) { return Y.reduce_meth_b(order, int(Y.dim())); },
            [](int order, int64_t n) { return order * n; });
    });
    ChecksScope off(false);
    check(Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_meth_b(1).nr_generators() == 1,
          ".reduce_meth_b(1): valid with the checks off");
    return test::finish("zonotope reduce_meth_b");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
