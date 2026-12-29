// test_lean_set_generators - the generators of a Zonotope and a ConZonotope against the oracle
//
// Bit for bit with the generators of CORALean's object of the same raw data (zonotope.build,
// conZonotope.build): generators returns them as stored, also none and zero ones.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/generators.m [constructor]
// ORACLE: contSet/@conZonotope/generators.m [constructor]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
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
using oracle::fields;
using oracle::wire;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // the stored generators, one per row here and one per column in CORALean
    oracle::run("zonotope.build", [](oracle::Random &rnd) {
        for (const int64_t m : {0, 1, 4}) {
            const Tensor c = rnd.point(3), G = rnd.matrix(3, m);
            const Zonotope Z(c, G.matrix_transpose());
            const lean::Reply reply =
                lean::ask("zonotope.build", {fields("Z", {{"c", wire(c)}, {"G", wire(G)}})});
            oracle::same("zonotope m = " + std::to_string(m), Z.generators().matrix_transpose(),
                         reply.member("Z"), "G");
        }
    });
    // the constraints do not change the generators; the identity map returns the object as built
    oracle::run("conZonotope.build", [](oracle::Random &rnd) {
        for (const int64_t m : {1, 5}) {
            const Tensor c = rnd.point(3), G = rnd.matrix(3, m), A = rnd.matrix(2, m),
                         b = rnd.point(2);
            const ConZonotope C(c, G.matrix_transpose(), A, b);
            const lean::Reply reply = lean::ask(
                "conZonotope.build",
                {fields("cZ", {{"c", wire(c)}, {"G", wire(G)}, {"A", wire(A)}, {"b", wire(b)}}),
                 {"M", lean::Tensor(Tensor::eye(3))}});
            oracle::same("conZonotope m = " + std::to_string(m), C.generators().matrix_transpose(),
                         reply.member("cZ"), "G");
        }
    });
    return test::finish("lean set generators");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
