// test_lean_polytope_normalize_rows - the normalizations of a polytope's rows
//
// priv_normalize_offsets and priv_normalize_rows (priv_compact.cpp) against the oracle's
// polytope.compactRows (HalfspaceRows.normalizeOffsetsFloat, normalizeRowsFloat), bit for bit at
// nearest, on the rows of test_lean_polytope_compact_rows. No theorem covers them: the rounded
// divisions tilt the halfspaces, so the row is tested, not certified.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ORACLE: contSet/@polytope/private/priv_normalizeConstraints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "oracle_testing.h"
#include "polytope_rows_oracle_testing.h"
#include "sets/polytope/private/priv.h"
#include "testing.h"

#include <cstdint>
#include <string>

using cora::sets::HostH;
namespace oracle = test::oracle;
using test::rows::aux_call;
using test::rows::aux_check;
using test::rows::aux_polytope;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("polytope.compactRows", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 3, 5}) {
            for (int variant = 0; variant < 4; ++variant) {
                const HostH H = aux_polytope(rnd, n, variant);
                const std::string at =
                    " n = " + std::to_string(n) + " variant " + std::to_string(variant);
                HostH offsets = H, rows = H;
                cora::sets::priv_normalize_offsets(offsets);
                aux_check("normalize offsets" + at, offsets, aux_call(H, "normalizeOffsets", 0));
                cora::sets::priv_normalize_rows(rows);
                aux_check("normalize rows" + at, rows, aux_call(H, "normalizeRows", 0));
            }
        }
    });
    return test::finish("lean polytope normalize rows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
