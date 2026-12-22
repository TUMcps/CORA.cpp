// test_lean_interval_mink_diff - Interval::mink_diff against the CORALean
//
// oracle (its `minkDiff`), bit for bit at nearest: a box subtrahend, and the inner difference of a
// zonotope by its support along the axes (Interval.minkDiffSupport, minkDiffSupport_inner)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ORACLE: contSet/@interval/minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("interval.minkDiff", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            // S narrower than I, so the difference is not empty
            const Interval I = rnd.box(n), S = I.enlarge(0.3);
            const Interval R = I.mink_diff(S);
            const lean::Interval O = lean::Interval(I).mink_diff(lean::Interval(S));
            test::oracle::check(R, O);
        }
        // a zonotope narrower than I, else the difference is empty, which the oracle does not say
        for (const int n : {1, 2, 5, 20}) {
            const Interval B = rnd.box(n), I(B.inf() - 1.0, B.sup() + 1.0);
            const Zonotope Z = rnd.zonotope(n, 2 * n);
            const Zonotope S(Z.center(), Z.generators() * (0.1 / double(2 * n)));
            const Interval R = I.mink_diff(static_cast<const ContSet &>(S));
            const lean::Interval O = lean::Interval(I).mink_diff(lean::Zonotope(S));
            test::oracle::check(R, O);
        }
    });
    return test::finish("lean interval mink_diff");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
