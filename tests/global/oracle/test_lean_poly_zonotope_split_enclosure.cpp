// test_lean_poly_zonotope_split_enclosure - PolyZonotope::split(dim) inside CORALean's halves
//
// CONTAINMENT at binary64, not bit-exact: the oracle rounds outward, so the interval hull of its
// two halves contains the hull of CORA.cpp's (the cut at the middle of the outward-rounded box
// moves by an ulp, so a half of the oracle need not contain the same half of CORA.cpp). The
// bit-exact halves at nearest: test_lean_poly_zonotope_split. No ORACLE tag: the row is tagged
// there.

// Authors:       Claude Sonnet 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/split.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "oracle_testing.h"
#include "poly_zonotope_oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;
using oracle::PolyDims;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shapes the splits are tried on: a point, dependent generators only, independent ones only,
/// and both.
const std::vector<PolyDims> kDims = {{2, 0, 2, 0}, {2, 3, 2, 0},  {1, 0, 1, 2},
                                     {3, 6, 3, 2}, {4, 12, 4, 3}, {5, 20, 6, 4}};

/// The smallest box that holds the interval enclosures of both halves.
Interval aux_hull(const PolyZonotope &a, const PolyZonotope &b) {
    return a.interval().convex_hull(b.interval());
}

/// The smallest box that holds the interval enclosures of both halves of the oracle.
lean::Interval aux_hull(const lean::PolyZonotope &a, const lean::PolyZonotope &b) {
    const auto [alo, ahi] = a.interval().gather();
    const auto [blo, bhi] = b.interval().gather();
    std::vector<double> lo = alo.data(), hi = ahi.data();
    for (std::size_t i = 0; i < lo.size(); ++i) {
        lo[i] = std::min(lo[i], blo.data()[i]);
        hi[i] = std::max(hi[i], bhi.data()[i]);
    }
    const int64_t n = int64_t(lo.size());
    return lean::Interval(Interval(Tensor::from_data(lo, {n}), Tensor::from_data(hi, {n})));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // along every coordinate of 4 random sets of each shape: the oracle's halves enclose CORA.cpp's
    oracle::run("polyZonotope.split", [](oracle::Random &rnd) {
        const lean::DTypeScope binary64("binary64");
        for (const PolyDims &s : kDims) {
            for (int rep = 0; rep < 4; ++rep) {
                const PolyZonotope P = oracle::poly_of(oracle::poly_columns(rnd, s));
                const lean::PolyZonotope L(P);
                for (int64_t d = 0; d < s.n; ++d) {
                    const auto [a, b] = P.split(d);
                    const auto [la, lb] = L.split(d);
                    oracle::check_inside(aux_hull(a, b), aux_hull(la, lb));
                }
            }
        }
    });

    return test::finish("lean poly_zonotope split enclosure");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
