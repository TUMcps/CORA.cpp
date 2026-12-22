// test_lean_zonotope_intersect_strip - Zonotope::intersect_strip against the CORALean oracle
//
// Bit for bit. For a given gain Lambda the oracle's `zonotope.intersectStripCora` has CORA.cpp's
// center c + Lambda (y - C c) and the generators [(I - Lambda C) G, Lambda diag(phi)]. The rounding
// of the interval matrix adds generators, all zero at nearest, which the test drops. (`zonotope.
// intersectStrip` forms the center as (I - Lambda C) c + Lambda y and is only compared by its
// interval in test_lean_zonotope_measures_bound.) The choice of the gain is not compared: for
// "normGen" (the default) the oracle gets the gain CORA.cpp computes, G G' C' (C G G' C' +
// diag(phi^2))^-1, and the sets agree bit for bit.

// Authors:       Claude Sonnet 5.5
// Written:       22-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ORACLE: contSet/@zonotope/intersectStrip.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The generators (rows) of Z without the zero ones.
Tensor aux_nonzero_rows(const Tensor &G) {
    const int64_t n = G.shape()[1];
    const std::vector<double> data = G.data();
    std::vector<double> kept;
    for (std::size_t row = 0; row * n < data.size(); ++row) {
        const auto first = data.begin() + row * n;
        if (std::any_of(first, first + n, [](double x) { return x != 0.0; })) {
            kept.insert(kept.end(), first, first + n);
        }
    }
    return Tensor::from_data(kept, {int64_t(kept.size()) / n, n});
}

/// CORA.cpp's result at a gain against the oracle's, with no error interval at nearest.
void aux_check(const Zonotope &Z, const Zonotope &mine, const Tensor &C, const Tensor &phi,
               const Tensor &y, const Tensor &Lambda) {
    const auto [theirs, error] = lean::Zonotope(Z).intersect_strip_cora(C, phi, y, Lambda).gather();
    const std::vector<double> lo = error.inf().data(), hi = error.sup().data();
    test::check(std::all_of(lo.begin(), lo.end(), [](double x) { return x == 0.0; }) &&
                    std::all_of(hi.begin(), hi.end(), [](double x) { return x == 0.0; }),
                "intersectStripCora: no error interval at nearest");
    oracle::check("intersectStripCora.c", mine.center(), theirs.center());
    oracle::check("intersectStripCora.G", aux_nonzero_rows(mine.generators()),
                  aux_nonzero_rows(theirs.generators()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("zonotope.intersectStripCora", [](oracle::Random &rnd) {
        for (const auto &[n, m, k] : {std::tuple{2, 3, 1}, {3, 5, 2}, {5, 12, 3}}) {
            const Zonotope Z = rnd.zonotope(n, m);
            const Tensor C = rnd.matrix(k, n), Lambda = rnd.matrix(n, k), y = rnd.vector(k);
            const Tensor phi = Tensor::from_data({0.5, 1.5, 1.0}, {3, 1}).slice(-2, 0, k);
            // CORA.cpp's result at a given gain and by "normGen" at the gain it computes
            const Tensor half = phi.squeeze(-1), mid = y.squeeze(-1);
            aux_check(Z, Z.intersect_strip(C, half, mid, Lambda), C, phi, y, Lambda);
            const Tensor G = Z.generators().matrix_transpose();
            const Tensor N = G.matmul(G.matrix_transpose()).matmul(C.matrix_transpose());
            const Tensor gain = N.matmul((C.matmul(N) + phi.square().diag()).inv());
            aux_check(Z, Z.intersect_strip(C, half, mid), C, phi, y, gain);
        }
    });
    return test::finish("lean zonotope intersect_strip");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
