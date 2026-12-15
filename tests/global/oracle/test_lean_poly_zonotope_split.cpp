// test_lean_poly_zonotope_split - PolyZonotope::split(dim) against the CORALean oracle
//
// split cuts the interval enclosure of the set (the box of zonotope(P)) at its center along one
// coordinate and takes each half as a polynomial zonotope: the oracle's `polyZonotope.split`
// (PolyZonotope.splitBox), where the halves agree with CORA.cpp's bit for bit at nearest, on
// fresh factors that agree up to a renaming (the containment at binary64:
// test_lean_poly_zonotope_split_enclosure). No box of a case has a subnormal width: CORALean halves
// with `half`, which is NaN on a subnormal at nearest, where CORA.cpp's 0.5 x is the subnormal; a
// zero width is exact.

// Authors:       Claude Sonnet 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polyZonotope/split.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/poly_zonotope.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "oracle_testing.h"
#include "poly_zonotope_oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;
using oracle::PolyDims;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shapes the splits are tried on: a point (no generator, a zero width), dependent
/// generators only, independent ones only, and both.
const std::vector<PolyDims> kDims = {{2, 0, 2, 0}, {2, 3, 2, 0},  {1, 0, 1, 2},
                                     {3, 6, 3, 2}, {4, 12, 4, 3}, {5, 20, 6, 4}};

/// A set of the shape drawn from rnd, as CORA.cpp's constructor reads it.
PolyZonotope aux_set(oracle::Random &rnd, const PolyDims &s) {
    return oracle::poly_of(oracle::poly_columns(rnd, s));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // both halves along every coordinate, bit for bit: 12 random sets of each shape
    oracle::run("polyZonotope.split", [](oracle::Random &rnd) {
        for (const PolyDims &s : kDims) {
            for (int rep = 0; rep < 12; ++rep) {
                const PolyZonotope P = aux_set(rnd, s);
                const lean::PolyZonotope L(P);
                for (int64_t d = 0; d < s.n; ++d) {
                    const auto [a, b] = P.split(d);
                    const auto [la, lb] = L.split(d);
                    const std::string at = " (dim " + std::to_string(d) + ")";
                    oracle::check_renamed("split.lower" + at, a, la);
                    oracle::check_renamed("split.upper" + at, b, lb);
                }
            }
        }
    });

    return test::finish("lean poly_zonotope split");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
