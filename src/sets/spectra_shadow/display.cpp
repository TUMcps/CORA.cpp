// display - the text of a spectrahedral shadow
//
// Syntax:
//           std::cout << S;
//           std::string s = S.display();
//
// Inputs:
//           S - a spectrahedral shadow
//
// Outputs:
//           s - the block of the set as text
//
// See also: ContSet::display

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/display.m
// CORA: contSet/@spectraShadow/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Record SpectraShadow::record_impl() const {
    // 1. the fields that build the set again
    return Record{.type = "SpectraShadow",
                  .summary = "dimension " + std::to_string(dim()),
                  .fields = {{"A", A_}, {"c", c_}, {"G", G_}},
                  .variable = "S"};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
