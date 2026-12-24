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
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The verdict against the partner is the oracle's; a partner 100 away is proven disjoint.
template <class Partner>
void aux_partner(const ConPolyZono &S, const lean::ConPolyZono &L, const Partner &T, double shift) {
    const bool mine = S.is_intersecting(static_cast<const ContSet &>(T));
    oracle::check(mine, L.is_intersecting(T));
    test::check(shift == 0.0 || !mine, "a partner far away is disjoint");
}

} // namespace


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
    // every other partner, near the set and far from it: the verdicts of the linear program
    oracle::run("conPolyZonoPartners", [](oracle::Random &rnd) {
        const ConPolyZono S = oracle::con_poly_zono(rnd, {2, 4, 3, 2, 2, 3});
        const lean::ConPolyZono L(S);
        for (const double shift : {0.0, 100.0}) {
            const Tensor by = Tensor::ones({2}) * shift + S.c();
            const Zonotope Z = rnd.zonotope(2, 3) * 0.1 + by;
            aux_partner(S, L, Z, shift);
            aux_partner(S, L, ConZonotope(Z), shift);
            aux_partner(S, L, ZonoBundle({Z, Z}), shift);
            aux_partner(S, L, PolyZonotope(Z), shift);
            aux_partner(S, L, ConPolyZono(Z), shift);
            aux_partner(S, L, Capsule(by, rnd.point(2) * 0.1, 0.1), shift);
        }
    });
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
