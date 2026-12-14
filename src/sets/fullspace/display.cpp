// display - the fields of the whole space: its dimension
//
// The dimension n, as Fullspace(n) and MATLAB's fullspace(n) take it.
//
// Syntax:
//           std::string text = fs.display();
//           std::cout << fs;
//           Record r = fs.record();
//
// Inputs:
//           fs - the whole space
//
// Outputs:
//           text - the block "Fullspace (dimension 2):" and the dimension
//           r - the class, the summary and the field n
//
// See also: ContSet::display, cora/global/display.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@fullspace/display.m
// CORA: contSet/@fullspace/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/sets/fullspace/fullspace.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Record Fullspace::record_impl() const {
    // 1. result: the dimension
    return Record{.type = "Fullspace",
                  .summary = "dimension " + std::to_string(dim()),
                  .fields = {{"n", dim()}},
                  .matlab = "fullspace",
                  .variable = "fs"};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
