// display - the text that describes a level set, as CORA's levelSet.display
//
// The dimension and the comparisons of the constraints. CORA prints the symbolic equations; an
// Expr has no text form, so the constraints themselves are not printed.
//
// Syntax:
//           std::string text = ls.display();
//           std::cout << ls;
//
// Inputs:
//           -
//
// Outputs:
//           text - the class, the dimension and the comparisons
//
// See also: -

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@levelSet/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/level_set/level_set.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::string LevelSet::display_impl() const {
    // 1. the header
    std::string text = "levelSet\n- dimension: " + std::to_string(dim()) + "\n- constraints:";
    // 2. one per comparison
    for (const CompOp op : ops_) {
        text += op == CompOp::le ? " f <= 0" : op == CompOp::lt ? " f < 0" : " f == 0";
    }
    // 3. the text
    return text + "\n";
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
