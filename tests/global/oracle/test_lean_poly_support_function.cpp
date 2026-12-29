// test_lean_poly_support_function - support functions of polynomial zonotopes against CORALean
//
// Along a direction alone, support_function of a polynomial zonotope and of a constrained one is
// the largest value over the zonotope that contains the set, the method "interval" the upper end of
// the interval of the set mapped by the direction. Both steps are CORALean's, compared bit for bit.
//
// See also: PolyZonotope::support_function, ConPolyZono::support_function

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polyZonotope/supportFunc_.m
// ORACLE: contSet/@conPolyZono/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_oracle_testing.h"
#include "cora/global/oracle/con_poly_zono.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "oracle_testing.h"
#include "poly_zonotope_oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shapes the functions are tried on.
const std::vector<oracle::PolyDims> kDims = {
    {1, 3, 2, 1}, {2, 6, 3, 2}, {3, 9, 4, 3}, {4, 12, 4, 0}};

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // by the zonotope around the set
    oracle::run("polyZonotope.zonotope", [](oracle::Random &rnd) {
        for (const oracle::PolyDims &s : kDims) {
            const PolyZonotope S = oracle::poly_of(oracle::poly_columns(rnd, s));
            const Tensor d = rnd.direction(s.n);
            const lean::Zonotope Z = lean::PolyZonotope(S).zonotope();
            oracle::check(S.support_function(d), Z.support_function(d));
            oracle::check(S.support_function(d, "lower").item(), -Z.support_function(-d));
        }
    });
    // by the interval of the image under the direction
    oracle::run("polyZonotope.mtimes", [](oracle::Random &rnd) {
        for (const oracle::PolyDims &s : kDims) {
            const PolyZonotope S = oracle::poly_of(oracle::poly_columns(rnd, s));
            const Tensor d = rnd.direction(s.n);
            const lean::Interval I =
                lean::PolyZonotope(S).linear_map(d.reshape({1, s.n})).interval();
            oracle::check(S.support_function(d, "upper", "interval").item(),
                          I.gather().second.item());
        }
    });
    // with constraints, which the zonotope drops
    oracle::run("conPolyZono.zonotope", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 4}) {
            const ConPolyZono S = oracle::con_poly_zono(rnd, {n, 6, 3, 2, 1, 2});
            const Tensor d = rnd.direction(n);
            const lean::Zonotope Z = lean::ConPolyZono(S).zonotope();
            oracle::check(S.support_function(d), Z.support_function(d));
        }
    });
    return test::finish("lean poly support_function");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
