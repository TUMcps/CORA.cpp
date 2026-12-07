// test_poly_zonotope_empty - PolyZonotope empty: the empty polynomial zonotope is refused
//
// A polynomial zonotope has no empty member here: empty(n) is Error::not_supported, a negative
// dimension Error::wrong_value.

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polyZonotope/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "testing.h"


using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    check(test::raises([] { PolyZonotope::empty(2); }, Error::not_supported),
          "empty: refused as not supported");
    check(test::raises([] { PolyZonotope::empty(-1); }, Error::wrong_value),
          "empty: a negative dimension");
    ChecksScope off(false);
    check(test::raises([] { PolyZonotope::empty(0); }, Error::not_supported),
          "empty: still refused with the checks off");
    return test::finish("poly_zonotope empty");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
