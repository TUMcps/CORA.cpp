// test_zonotope_reduce_cluster - Zonotope reduce_cluster: generators clustered by direction
//
// The stated property on random zonotopes: the result holds the zonotope, keeps the center and has
// at most order * n generators. The other cluster methods are
// refused.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Anna Kopetzki
// CORA: contSet/@zonotope/private/priv_reduceCluster.m
// PROPERTY: contSet/@zonotope/private/priv_reduceCluster.m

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
        check(close(Z.reduce_cluster(3).generators(), Z.generators()), b + ": few generators stay");
        check(test::raises([&] { Z.reduce_cluster(1, 2); }, Error::not_supported), b + ": option");
        // the stated property on random zonotopes
        Rng rng(2026);
        test::check_reduction(
            "cluster", rng, [](const Zonotope &Y, int order) { return Y.reduce_cluster(order); },
            [](int order, int64_t n) { return order * n; });
    });
    ChecksScope off(false);
    check(Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_cluster(1).nr_generators() == 1,
          ".reduce_cluster(1): valid with the checks off");
    return test::finish("zonotope reduce_cluster");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
