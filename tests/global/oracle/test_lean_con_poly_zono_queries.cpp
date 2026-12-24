// test_lean_con_poly_zono_queries - conversion and queries of a cPZ against the oracle
//
// Random capsules in dimensions 1 to 3, random constrained polynomial zonotopes against polytopes
// with inequality and equality rows and against boxes (both verdicts occur), and differences with
// zonotopes of two generators and with three vertices, bit for bit at nearest.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@capsule/conPolyZono.m
// ORACLE: contSet/@conPolyZono/isIntersecting_.m
// ORACLE: contSet/@conPolyZono/minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_oracle_testing.h"
#include "cora/global/oracle/con_poly_zono.h"
#include "cora/global/oracle/request.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("conPolyZono.minkDiffV")) {
        return 0;
    }
    oracle::run("capsuleConPolyZono", [](oracle::Random &rnd) {
        for (int64_t n = 1; n <= 3; ++n) {
            const Capsule C = rnd.capsule(n);
            oracle::check(ConPolyZono(C), lean::ConPolyZono::from_capsule(C));
        }
    });
    // the intersection test: both verdicts must occur
    int met = 0, missed = 0;
    oracle::run("conPolyZonoIsIntersecting", [&](oracle::Random &rnd) {
        const ConPolyZono S = oracle::con_poly_zono(rnd, {2, 4, 3, 2, 2, 3});
        const lean::ConPolyZono L(S);
        for (int i = 0; i < 4; ++i) {
            const Polytope P(rnd.matrix(2, 2), rnd.matrix(1, 2).squeeze(0) * 3.0);
            const bool res = S.is_intersecting(P);
            oracle::check(res, L.is_intersecting(P));
            met += res ? 1 : 0;
            missed += res ? 0 : 1;
            const Polytope line(rnd.matrix(1, 2), rnd.matrix(1, 1).squeeze(0), rnd.matrix(1, 2),
                                rnd.matrix(1, 1).squeeze(0) * 3.0);
            oracle::check(S.is_intersecting(line), L.is_intersecting(line));
            const Tensor lo = rnd.matrix(1, 2).squeeze(0) * 3.0;
            const Interval I(lo, lo + 1.0);
            oracle::check(S.is_intersecting(I), L.is_intersecting(I));
        }
    });
    test::check(met > 0 && missed > 0, "both verdicts occur");
    // the difference with a zonotope and with the hull of three points
    oracle::run("conPolyZonoMinkDiff", [](oracle::Random &rnd) {
        const ConPolyZono S = oracle::con_poly_zono(rnd, {2, 3, 3, 1, 1, 2});
        const lean::ConPolyZono L(S);
        const Zonotope Z = rnd.zonotope(2, 2);
        oracle::check(static_cast<const ConPolyZono &>(*S.mink_diff(Z)), L.mink_diff(Z));
        const Polytope V(rnd.matrix(3, 2));
        oracle::check(static_cast<const ConPolyZono &>(*S.mink_diff(V)),
                      L.mink_diff_v(V.vertices().matrix_transpose()));
    });
    return test::finish("lean con_poly_zono queries");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
