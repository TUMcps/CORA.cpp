// test_lean_interval_trig - the sine and the cosine of boxes
//
// cos and sin of CORA.cpp, bit for bit against CORALean's interval.cosExtrema and sinExtrema at
// round-to-nearest, on narrow, wide and far boxes. The theorems are at the reals.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/cos.m [reals]
// ORACLE: contSet/@interval/sin.m [reals]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // boxes narrower and wider than a period, around the origin and away from it
    oracle::run("interval.cosExtrema", [](oracle::Random &rnd) {
        for (const double scale : {0.1, 1.0, 4.0, 20.0}) {
            const Tensor c = rnd.vector(8) * scale, r = rnd.vector(8).abs() * scale;
            const Interval I(c - r, c + r);
            oracle::check(I.cos(), lean::Interval(I).cos_extrema());
        }
    });
    oracle::run("interval.sinExtrema", [](oracle::Random &rnd) {
        for (const double scale : {0.1, 1.0, 4.0, 20.0}) {
            const Tensor c = rnd.vector(8) * scale, r = rnd.vector(8).abs() * scale;
            const Interval I(c - r, c + r);
            oracle::check(I.sin(), lean::Interval(I).sin_extrema());
        }
    });
    return test::finish("lean interval trig");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
