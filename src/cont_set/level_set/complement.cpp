// complement - the complement of a level set with one inequality
//
//           { f <= 0 } -> { -f < 0 },  { f < 0 } -> { -f <= 0 }
//
// Raises Error::not_supported for a set with several constraints or with an '==' constraint.
//
// Syntax:
//           C = L.complement();
//
// Inputs:
//           L - a level set with one constraint f <= 0 or f < 0
//
// Outputs:
//           C - the level set of the points outside
//
// See also: split_equality

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Niklas Kochdumper
// CORA: contSet/@levelSet/not.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/level_set/level_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LevelSet::complement are wrong.
void aux_check_inputs(const LevelSet &self, const std::vector<CompOp> &ops) {
    if (!(self.num_equations() == 1 && ops.front() != CompOp::eq)) {
        CORA_FAIL(Error::not_supported,
                  std::string("complement: only a single constraint with '<' or '<=' has a "
                              "complement"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LevelSet LevelSet::complement() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, ops_);
    }

    // 1. the sign of f flips and the strictness swaps
    return {-eq_.front(), dim(), ops_.front() == CompOp::le ? CompOp::lt : CompOp::le};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
