// test_lean_zonotope_reduce_combastel - Zonotope::reduce_combastel against the CORALean oracle
//
// The shortest generators boxed, the others kept in their order: CORA.cpp's reduce_combastel on
// the lean backend against the oracle's zonotope.reduce with method combastelCora (CORA.cpp's
// order, the square root at 53 bits; proven by Zonotope.reduceCombastelCora_outer), bit for bit at
// nearest. Random zonotopes of two to six dimensions at orders that reduce and that do not, zero
// generators (dropped first) and generators of one length (a tie goes to the first).

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ORACLE: contSet/@zonotope/private/priv_reduceCombastel.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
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

/// CORA.cpp's reduce_combastel of Z at the order against the oracle's.
void aux_check(const std::string &what, const Zonotope &Z, int order) {
    const Json request = Json::object()
                             .set("op", "zonotope.reduce")
                             .set("dtype", cora::lean::dtype())
                             .set("Z", cora::lean::Wire(cora::lean::Zonotope(Z)).json)
                             .set("method", "combastelCora")
                             .set("order", int64_t(order))
                             .set("p", int64_t(53));
    const Json reply = cora::lean::call(request);
    const cora::lean::Zonotope theirs =
        cora::lean::Zonotope::from_json(cora::lean::dtype(), reply.at("Z"));
    test::check(oracle::agree(what, Z.reduce_combastel(order), theirs), what);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("zonotope.reduce", [](oracle::Random &rnd) {
        // random zonotopes at orders that reduce, and one that does not
        for (int64_t n : {2, 3, 6}) {
            const Zonotope Z = rnd.zonotope(n, 4 * n);
            for (int order : {1, 2, 3, 4}) {
                aux_check("combastel n = " + std::to_string(n) + ", order " + std::to_string(order),
                          Z, order);
            }
        }
        // zero generators (dropped before the count) and a tie of lengths (the first is boxed)
        const Tensor c = Tensor::from_data({0.5, -1.0}, {2});
        const Zonotope zero(c, Tensor::from_data({1.0, 0.5, 0.0, 0.0, 0.2, -0.3, 0.0, 0.0, 0.3, 0.2,
                                                  -0.3, 0.2, 2.0, 1.0},
                                                 {7, 2}));
        aux_check("combastel with zero generators and a tie", zero, 2);
        aux_check("combastel with zero generators, nothing to reduce", zero, 3);
    });
    return test::finish("lean zonotope reduce_combastel");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
