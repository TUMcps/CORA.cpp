// test_lean_query_vertices - the matrix polytope without vertices against CORALean
//
// A matrix polytope is empty exactly if it has no vertex (CORALean's theorem on
// `VPolytope.hasNoVertex`): representsa("emptySet") answers that.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: matrixSet/@matPolytope/isempty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;
using oracle::wire;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Without a vertex and with 1 and 3 of them, of several shapes.
void aux_vertices(oracle::Random &rnd) {
    for (const int64_t r : {1, 2}) {
        for (const int64_t c : {1, 3}) {
            for (const int64_t p : {0, 1, 3}) {
                std::vector<Tensor> V;
                Json list = Json::array();
                for (int64_t k = 0; k < p; ++k) {
                    V.push_back(rnd.matrix(r, c));
                    list.push(wire(V.back()));
                }
                const Tensor stacked = p == 0 ? Tensor::zeros({0, r, c}) : Tensor::stack(V);
                const lean::Reply reply =
                    lean::ask("query.hasNoVertex",
                              {{"r", r}, {"c", c}, {"V", lean::Wire(list, oracle::dtype())}});
                test::check(Polytope::matrix(stacked).representsa("emptySet") ==
                                reply.get<bool>("value"),
                            "matPolytope: isempty");
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("query.hasNoVertex")) {
        return test::finish("lean query vertices");
    }
    oracle::run("query.hasNoVertex", aux_vertices);
    return test::finish("lean query vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
