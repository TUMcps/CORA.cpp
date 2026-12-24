// test_lean_zonotope_cubic_map - Zonotope::cubic_map against the CORALean oracle
//
// Bit for bit at nearest: one generator per monomial of the factors of a zonotope with a nonzero
// center, for one and several dimensions, outputs and generators, among them a zonotope without
// generators. The eigen backend sums its dot products in another order: within tolerance there.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/cubMap.m
// ORACLE: contSet/@contSet/cubMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("zonotope.cubMap", [](oracle::Random &rnd) {
        const std::vector<std::pair<int, int>> sizes{{1, 0}, {1, 1}, {1, 3}, {2, 2}, {3, 4}};
        for (const auto &[n, m] : sizes) {
            const Zonotope Z =
                m == 0 ? Zonotope(rnd.point(n), Tensor::zeros({0, n})) : rnd.zonotope(n, m);
            // one output and as many as states
            for (const int outputs : {1, n}) {
                std::vector<std::vector<Tensor>> T(outputs);
                lean::Zonotope::Tensor3 theirs;
                for (std::vector<Tensor> &block : T) {
                    for (int k = 0; k < n; ++k) {
                        block.push_back(rnd.matrix(n, n));
                    }
                    theirs.emplace_back(block.begin(), block.end());
                }
                oracle::check(Z.cubic_map(T), lean::Zonotope(Z).cub_map(theirs));
            }
        }
    });
    return test::finish("lean zonotope cubic_map");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
