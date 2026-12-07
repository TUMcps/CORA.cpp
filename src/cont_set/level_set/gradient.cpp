// gradient - the gradient of LevelSet
//
// Syntax:
//           res = L.gradient(i, j);
//
// Inputs:
//           i - a int64_t
//           j - a int64_t
//
// Outputs:
//           res - an Expr
//
// See also: level_set

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of LevelSet, split from level_set.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/level_set/level_set.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <string>


using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LevelSet::gradient are wrong.
void aux_check_inputs(const LevelSet &self, int64_t i, int64_t j) {
    if (!(i >= 0 && i < self.num_equations() && j >= 0 && j < self.dim())) {
        CORA_FAIL(Error::wrong_value, "gradient: the constraint " + std::to_string(i) +
                                          " and state " + std::to_string(j) + " must lie in " +
                                          std::to_string(self.num_equations()) + " x " +
                                          std::to_string(self.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

const Expr &LevelSet::gradient(int64_t i, int64_t j) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, i, j);
    }

    // 1. the entry
    return grad_[std::size_t(i)][std::size_t(j)];
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
