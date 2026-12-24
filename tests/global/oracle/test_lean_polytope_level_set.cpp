// test_lean_polytope_level_set - the level set of a polytope against CORALean
//
// The oracle gives the rows A x - b <= 0; the functions of CORA.cpp's level set take their values
// at 0 and at the unit points, -b and the columns of A minus b, bit for bit at nearest.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polytope/levelSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("polytope.levelSet")) {
        return 0;
    }
    oracle::run("polytopeLevelSet", [](oracle::Random &rnd) {
        for (int64_t n = 1; n <= 3; ++n) {
            const Polytope P(rnd.matrix(4, n), rnd.matrix(1, 4).squeeze(0), rnd.matrix(1, n),
                             rnd.matrix(1, 1).squeeze(0));
            const lean::Reply reply = lean::ask("polytope.levelSet", {{"P", lean::Polytope(P)}});
            const Tensor A = reply.get<lean::Tensor>("A").gather();
            const Tensor b = reply.get<lean::Tensor>("b").gather().squeeze(-1);
            const LevelSet ls = P.level_set();
            oracle::check(ls.fun_han(Tensor::zeros({n})), b * -1.0);
            const Tensor I = Tensor::eye(n);
            for (int64_t j = 0; j < n; ++j) {
                oracle::check(ls.fun_han(I.slice(0, j, j + 1).squeeze(0)),
                              A.slice(1, j, j + 1).squeeze(-1) - b);
            }
        }
    });
    return test::finish("lean polytope level_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
