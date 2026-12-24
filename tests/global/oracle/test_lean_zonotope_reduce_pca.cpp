// test_lean_zonotope_reduce_pca - Zonotope::reduce_pca against the CORALean oracle
//
// The box in the principal axes is CORALean's `Zonotope.reducePCA` at the axes CORA.cpp computes
// (`zonotope.reducePCA`; reducePCA_outer holds for every U), bit for bit at nearest: the reach
// along every axis, widened by the distance of the axes from orthogonal. Random zonotopes of one to
// six dimensions, zero generators (dropped before the count) and at most n generators (left as they
// are).

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/private/priv_reducePCA.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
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

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The axes reduce_pca takes: those of G' G for the rows G of the nonzero generators.
Tensor aux_axes(const Zonotope &Z) {
    const std::vector<double> size = Z.generators().abs().sum(-1).data();
    std::vector<int64_t> keep;
    for (std::size_t j = 0; j < size.size(); ++j) {
        if (size[j] > 0) {
            keep.push_back(int64_t(j));
        }
    }
    const Tensor G = Z.generators().take(keep, -2);
    return G.matrix_transpose().matmul(G).svd()[0];
}

/// CORA.cpp's reduce_pca of Z against the oracle's with the same axes.
void aux_check(const std::string &what, const Zonotope &Z) {
    const Json request = Json::object()
                             .set("op", "zonotope.reducePCA")
                             .set("dtype", cora::lean::dtype())
                             .set("Z", cora::lean::Wire(cora::lean::Zonotope(Z)).json)
                             .set("U", cora::lean::Wire(cora::lean::Tensor(aux_axes(Z))).json);
    const Json reply = cora::lean::call(request);
    const cora::lean::Zonotope theirs =
        cora::lean::Zonotope::from_json(cora::lean::dtype(), reply.at("Z"));
    test::check(oracle::agree(what, Z.reduce_pca(), theirs), what);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("zonotope.reducePCA", [](oracle::Random &rnd) {
        // 1. random zonotopes with more generators than dimensions, and with at most as many
        for (const int64_t n : {1, 2, 3, 6}) {
            for (const int64_t p : {n + 1, 4 * n, n}) {
                aux_check("pca n = " + std::to_string(n) + ", p = " + std::to_string(p),
                          rnd.zonotope(n, p));
            }
        }
        // 2. zero generators, dropped before the count
        const Tensor c = Tensor::from_data({0.5, -1.0}, {2});
        aux_check(
            "pca with zero generators",
            Zonotope(c, Tensor::from_data({1.0, 0.5, 0.0, 0.0, 0.2, -0.3, 0.3, 0.2}, {4, 2})));
        // 3. a small generator counts
        aux_check("pca with a small generator",
                  Zonotope(c, Tensor({{1.0, 0.5}, {0.2, -0.3}, {0x1p-8, 0x1p-9}})));
    });
    return test::finish("lean zonotope reduce_pca");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
