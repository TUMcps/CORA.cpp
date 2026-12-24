// test_lean_zonotope_reduce_adaptive - Zonotope::reduce_adaptive against the CORALean oracle
//
// The generators of least Girard metric boxed within a share of the box: random zonotopes of two
// to six dimensions at shares that keep everything, some and nothing, a zonotope with a zero
// generator, and one with a single generator.

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/private/priv_reduceAdaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("zonotope.reduce", [](oracle::Random &rnd) {
        // random zonotopes at shares that box nothing, some and everything
        for (int64_t n : {2, 3, 6}) {
            const Zonotope Z = rnd.zonotope(n, 3 * n);
            for (double share : {1e-6, 0.01, 0.1, 0.5, 1.0}) {
                oracle::check(Z.reduce_adaptive(share), lean::Zonotope(Z).reduce_adaptive(share));
            }
        }
        // a zero generator (metric 0, always boxed) and a single generator
        const Tensor c = Tensor::from_data({0.5, -1.0}, {2});
        const Zonotope zero(c, Tensor::from_data({1.0, 0.5, 0.0, 0.0, 0.2, -0.3}, {3, 2}));
        oracle::check(zero.reduce_adaptive(0.05), lean::Zonotope(zero).reduce_adaptive(0.05));
        // a share a little below the one that boxes the first generator: 2 |cumulated| = 2 and
        // 2 share |box| = 10 share, the box of Z being (3, 4)
        const Zonotope edge(c, Tensor::from_data({2.0, 1.0, 1.0, 3.0}, {2, 2}));
        oracle::check(edge.reduce_adaptive(0.19996),
                      lean::Zonotope(edge).reduce_adaptive(0.19996));
        const Zonotope one(c, Tensor::from_data({1.0, 0.5}, {1, 2}));
        oracle::check(one.reduce_adaptive(0.5), lean::Zonotope(one).reduce_adaptive(0.5));
    });
    return test::finish("lean zonotope reduce_adaptive");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
