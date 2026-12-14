// display - the fields of the empty set: its dimension
//
// The dimension n, as EmptySet(n) and MATLAB's emptySet(n) take it.
//
// Syntax:
//           std::string text = O.display();
//           std::cout << O;
//           Record r = O.record();
//
// Inputs:
//           O - the empty set
//
// Outputs:
//           text - the block "EmptySet (dimension 2):" and the dimension
//           r - the class, the summary and the field n
//
// See also: ContSet::display, cora/global/display.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@emptySet/display.m
// CORA: contSet/@emptySet/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/sets/empty_set/empty_set.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Record EmptySet::record_impl() const {
    // 1. result: the dimension
    return Record{.type = "EmptySet",
                  .summary = "dimension " + std::to_string(dim()),
                  .fields = {{"n", dim()}},
                  .matlab = "emptySet",
                  .variable = "O"};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
