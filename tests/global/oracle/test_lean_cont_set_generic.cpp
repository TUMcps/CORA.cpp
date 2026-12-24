// test_lean_cont_set_generic - isequal, decompose and times of every set against CORALean
//
// eq and ne of two intervals and of zonotopes, decompose into blocks (the oracle projects each
// block) and times with a factor, on an interval and a zonotope through the generic entry of
// CORA.cpp.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@contSet/decompose.m
// ORACLE: contSet/@contSet/eq.m
// ORACLE: contSet/@contSet/ne.m
// ORACLE: contSet/@contSet/times.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    const std::vector<std::pair<int, int>> sizes{{2, 3}, {5, 30}, {20, 200}};
    // equality, the blocks of decompose and the product with a factor
    oracle::run("isequal", [&](oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n), J = rnd.box(n);
            for (const Interval *K : {&I, &J}) {
                oracle::check(eq(I, *K, 0.0), lean::Interval(I).isequal(lean::Interval(*K), 0.0));
                oracle::check(ne(I, *K, 0.0), !lean::Interval(I).isequal(lean::Interval(*K), 0.0));
            }
        }
        for (const auto &[n, m] : sizes) {
            // isequal is structural
            const Zonotope Z = rnd.zonotope(n, m), Z2 = rnd.zonotope(n, m);
            // the oracle's test is structural and certified when true; CORA's accepts more
            test::check(eq(Z, Z) && lean::Zonotope(Z).isequal(lean::Zonotope(Z)),
                        "isequal: a set equals itself");
            test::check(ne(Z, Z2) && !lean::Zonotope(Z).isequal(lean::Zonotope(Z2)),
                        "isequal: two random sets differ");
        }
    });

    oracle::run("project", [&](oracle::Random &rnd) {
        for (const int n : {3, 5}) {
            // decompose into blocks
            const std::vector<std::array<int64_t, 2>> blocks{{0, 1}, {2, n - 1}};
            const Interval I = rnd.box(n);
            const Zonotope Z = rnd.zonotope(n, 2 * n);
            const ContSet &I_set = I, &Z_set = Z;
            const std::vector<Set> parts = I_set.decompose(blocks),
                                   zparts = Z_set.decompose(blocks);
            for (std::size_t k = 0; k < blocks.size(); ++k) {
                std::vector<int64_t> dims;
                for (int64_t d = blocks[k][0]; d <= blocks[k][1]; ++d) {
                    dims.push_back(d);
                }
                oracle::check(parts[k].as<Interval>(), lean::Interval(I).project(dims));
                oracle::check(zparts[k].as<Zonotope>(), lean::Zonotope(Z).project(dims));
            }
        }
    });

    oracle::run("times", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Tensor f = rnd.point(n);
            const Interval I = rnd.box(n);
            // times with a factor
            const ContSet &I_set = I;
            oracle::check(I_set.times(f).as<Interval>(),
                          lean::Interval(I).times(lean::Interval(Interval(f, f))));
            const Zonotope Z = rnd.zonotope(n, m);
            const ContSet &Z_set = Z;
            oracle::check(Z_set.times(f).as<Zonotope>(),
                          lean::Zonotope(Z).linear_map(f.expand_dims(-1).diag()));
        }
    });

    return test::finish("lean cont_set generic");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
