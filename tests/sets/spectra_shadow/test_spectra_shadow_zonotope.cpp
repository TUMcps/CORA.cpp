// test_spectra_shadow_zonotope - no enclosing zonotope without a semidefinite solver
//
//   ERROR      refused by its name, with and without the checks

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: there is no solver for semidefinite programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    const SpectraShadow S = SpectraShadow::inf(2);
    check(test::raises([&] { S.zonotope(); }, Error::not_supported), "refused");
    ChecksScope off(false);
    check(test::raises([&] { S.zonotope(); }, Error::not_supported), "refused with checks off");
    return test::finish("spectra_shadow zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
