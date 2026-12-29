// test_lean_dependent_terms - mat_exp::dependent_terms of a matrix zonotope
//
// CORALean runs the same terms generic in the scalar and proves at the reals that they enclose
// the square and the second order sum of every member (`MatExp.dependentTermsMatZonoFloat_outer`).
// Bit for bit; a certificate of the kind `reals`.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: matrixSet/@matZonotope/dependentTerms.m [reals]


// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;
using oracle::wire;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The center and the generators of CORA.cpp's matrix zonotope against those of the reply.
void aux_same(const std::string &what, const Zonotope &mine, const lean::Reply &theirs) {
    oracle::check(what + ": center", mine.center(), theirs.get<lean::Tensor>("c"));
    const auto G = theirs.get<std::vector<lean::Tensor>>("G");
    test::check(int64_t(G.size()) == mine.nr_generators(), what + ": as many generators");
    for (int64_t k = 0; k < mine.nr_generators() && std::size_t(k) < G.size(); ++k) {
        oracle::check(what + ": generator", mine.generators().slice(-3, k, k + 1).squeeze(0),
                      G[std::size_t(k)]);
    }
}

void aux_terms(oracle::Random &rnd) {
    // no generator, one, and enough pairs that their order shows
    for (const int64_t h : {0, 1, 4}) {
        const Tensor C = rnd.matrix(3, 3);
        std::vector<Tensor> generators;
        Json list = Json::array();
        for (int64_t i = 0; i < h; ++i) {
            generators.push_back(rnd.matrix(3, 3));
            list.push(wire(generators.back()));
        }
        const Zonotope A =
            Zonotope::matrix(C, h == 0 ? C.zeros_like({0, 3, 3}) : Tensor::stack(generators));
        const double r = rnd.uniform(0.01, 0.5);
        const auto [square, sum] = dynamics::mat_exp::dependent_terms(A, r);
        const lean::Reply reply = lean::ask(
            "matZonotope.dependentTerms",
            {{"mZ", lean::Wire(Json::object().set("c", wire(C)).set("G", list), oracle::dtype())},
             oracle::number("r", r)});
        aux_same("dependentTerms: square", square, reply.member("zSq"));
        aux_same("dependentTerms: sum", sum, reply.member("zH"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("matZonotope.dependentTerms")) {
        return test::finish("lean dependent terms");
    }
    oracle::run("matZonotope.dependentTerms", aux_terms);
    return test::finish("lean dependent terms");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
