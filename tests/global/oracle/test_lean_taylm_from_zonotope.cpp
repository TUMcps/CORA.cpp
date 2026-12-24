// test_lean_taylm_from_zonotope - the Taylor models of a zonotope against CORALean
//
// from_zonotope gives the linear model of every coordinate (`taylm.fromZonotope`, Zonotope.taylm;
// the oracle keeps terms of coefficient zero, CORA.cpp drops them), bit for bit at nearest.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/taylm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/taylm.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The zonotope's models against the oracle's, without the oracle's terms of coefficient zero.
void aux_from_zonotope(const Zonotope &Z, int order) {
    const std::vector<Taylm> mine = Taylm::from_zonotope(Z, order);
    const std::vector<lean::Taylm> theirs = lean::Taylm::from_zonotope(Z, order);
    test::check(mine.size() == theirs.size(), "fromZonotope: one model per coordinate");
    for (std::size_t i = 0; i < mine.size() && i < theirs.size(); ++i) {
        const std::string what = "fromZonotope " + std::to_string(i);
        std::map<Taylm::Monomial, double> terms;
        for (const auto &term : theirs[i].terms()) {
            if (term.second != 0.0) {
                terms.emplace(term.first, term.second);
            }
        }
        test::check(mine[i].get_coef() == terms, what + ": the terms");
        const auto r = mine[i].remainder();
        test::check(r == theirs[i].remainder(), what + ": the remainder");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    // the linear models of a zonotope: generators with zeros, a point, one coordinate
    oracle::run("taylm.fromZonotope", [](oracle::Random &rnd) {
        for (const int order : {1, 3, 6}) {
            aux_from_zonotope(Zonotope(rnd.point(3), rnd.matrix(5, 3)), order);
            aux_from_zonotope(Zonotope(rnd.point(1), rnd.matrix(2, 1)), order);
            aux_from_zonotope(Zonotope(rnd.point(2), rnd.point(2).zeros_like({0, 2})), order);
        }
        aux_from_zonotope(Zonotope(Tensor::from_data({0.0, 1.5}, {2}),
                                   Tensor::from_data({1.0, 0.0, 0.0, -2.0}, {2, 2})),
                          2);
    });
    return test::finish("lean taylm from_zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
