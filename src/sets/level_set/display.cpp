// display - the fields of a level set: its comparisons
//
// The comparisons f_i(x) <= 0, < 0 or == 0 of the constraints, one per line. The functions are
// symbolic expressions, which code does not print: a level set has no code.
//
// Syntax:
//           std::string text = ls.display();
//           std::cout << ls;
//           Record r = ls.record();
//
// Inputs:
//           ls - a level set
//
// Outputs:
//           text - the block "LevelSet (dimension 2, 1 constraint):" and the comparisons
//           r - the class, the summary and the field constraints
//
// See also: ContSet::display, cora/global/display.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@levelSet/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/sets/level_set/level_set.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Record LevelSet::record_impl() const {
    // 1. the comparisons, none yet
    std::string comparisons;
    // 2. one comparison per constraint
    for (std::size_t i = 0; i < ops_.size(); ++i) {
        const char *op = ops_[i] == CompOp::le ? " <= 0" : ops_[i] == CompOp::lt ? " < 0" : " == 0";
        comparisons += (i > 0 ? "\n" : "") + std::string("f") + std::to_string(i + 1) + "(x)" + op;
    }
    // 3. result: the comparisons; no code builds the functions
    return Record{.type = "LevelSet",
                  .summary = "dimension " + std::to_string(dim()) + ", " +
                             counted(int64_t(ops_.size()), "constraint"),
                  .fields = {{"constraints", comparisons, RecordField::derived}},
                  .variable = "ls",
                  .printable = false};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
