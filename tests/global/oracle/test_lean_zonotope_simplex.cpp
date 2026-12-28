// test_lean_zonotope_simplex - Zonotope::simplex against the CORALean oracle
//
// The n + 1 rows and offsets of random zonotopes of one to six dimensions, with fewer and with more
// generators than dimensions, of a flat zonotope and of a point, bit for bit.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/simplex.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The simplex of Z against the oracle's, which prints -0 as 0.
void aux_compare(const std::string &what, const Zonotope &Z) {
    const Polytope P = Z.simplex();
    oracle::check(what, Polytope(P.A() + 0.0, P.b() + 0.0),
                  lean::ask("zonotope.simplex", {{"Z", lean::Zonotope(Z)}, {"p", 1}})
                      .get<lean::Polytope>("P"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("zonotope.simplex", [](oracle::Random &rnd) {
        for (int64_t n = 1; n <= 6; ++n) {
            for (const int64_t m : {int64_t(1), n, 2 * n + 1}) {
                aux_compare("n = " + std::to_string(n) + ", m = " + std::to_string(m),
                            rnd.zonotope(n, m));
            }
        }
        // no extent in the last coordinate, and none at all
        aux_compare("flat", Zonotope(rnd.point(3), Tensor({{1.0, 0.5, 0.0}, {-0.25, 2.0, 0.0}})));
        aux_compare("a point", Zonotope(rnd.point(3), Tensor::zeros({0, 3})));
    });
    return test::finish("lean zonotope simplex");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
