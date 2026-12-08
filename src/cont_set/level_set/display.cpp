// display - the text that describes a level set
//
// The dimension and the comparison of each constraint. The expressions themselves are not printed.
//
// Syntax:
//           text = L.display();
//           std::cout << L;
//
// Inputs:
//           L - a level set
//
// Outputs:
//           text - the class name, the dimension and the comparison of each constraint
//
// See also: fun_han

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
