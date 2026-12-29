// test_lean_con_zonotope_enclose - the enclosure of a constrained zonotope and its image
//
// enclose, bit for bit against CORALean's conZonotope.encloseShared: center, generators and
// constraints, for a second set with as many factors, with more and with fewer.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@conZonotope/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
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

/// CORA.cpp's enclosure against the oracle's, the constraints as equalities.
void aux_check(const std::string &what, const ConZonotope &a, const ConZonotope &b) {
    const ConZonotope theirs = lean::ConZonotope(a).enclose_shared(b).nominal();
    const ConZonotope mine = a.enclose(b);
    oracle::check(what + " c", mine.c(), theirs.c());
    oracle::check(what + " G", mine.generators(), theirs.generators());
    oracle::check(what + " A", mine.A(), theirs.A());
    oracle::check(what + " b", mine.b(), theirs.b());
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // a set and an affine image of it, then the image plus a set with free factors
    oracle::run("conZonotope.encloseShared", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 4}) {
            const ConZonotope a = rnd.con_zonotope(n, n + 3, 2);
            const Tensor M = rnd.matrix(n, n);
            const ConZonotope image = a.linear_map(M);
            const ConZonotope longer = image.plus(ConZonotope(rnd.zonotope(n, 2)));
            const std::string what = "enclose n=" + std::to_string(n);
            aux_check(what + " same", a, image);
            aux_check(what + " longer", a, longer);
            aux_check(what + " shorter", longer, image);
        }
    });
    return test::finish("lean con zonotope enclose");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
