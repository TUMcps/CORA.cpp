// test_poly_zonotope_empty - PolyZonotope empty: the empty polynomial zonotope is refused
//
// A polynomial zonotope has no empty member here: empty(n) is Error::not_supported, a negative
// dimension Error::wrong_value. Property: both hold for random dimensions, and with the checks off
// every dimension, negative ones included, is refused as not supported.

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   16-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polyZonotope/empty.m
// PROPERTY: contSet/@polyZonotope/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "testing.h"

#include <cstdint>
#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    // random dimensions from a fixed seed: nonnegative ones refused, negative ones wrong
    cora::Rng rng(602);
    check(test::raises([] { PolyZonotope::empty(0); }, Error::not_supported), "empty: n = 0");
    check(test::raises([] { PolyZonotope::empty(-1); }, Error::wrong_value), "empty: n = -1");
    for (const double u : rng.uniform(20, 0.0, 1.0)) {
        const auto n = static_cast<int64_t>(u * 50.0);
        check(test::raises([n] { PolyZonotope::empty(n); }, Error::not_supported),
              "empty: refused as not supported, n = " + std::to_string(n));
        check(test::raises([n] { PolyZonotope::empty(-1 - n); }, Error::wrong_value),
              "empty: a negative dimension, n = " + std::to_string(-1 - n));
    }
    // with the checks off the dimension is not inspected: every call is refused alike
    ChecksScope off(false);
    for (const double u : rng.uniform(20, -50.0, 50.0)) {
        const auto n = static_cast<int64_t>(u);
        check(test::raises([n] { PolyZonotope::empty(n); }, Error::not_supported),
              "empty: still refused with the checks off, n = " + std::to_string(n));
    }
    return test::finish("poly_zonotope empty");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
