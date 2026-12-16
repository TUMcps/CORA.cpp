// gradient - the partial derivative of a constraint
//
//           d f_i / d x_j
//
// The derivatives are formed when the level set is built. Raises Error::wrong_value if i or j is
// out of range.
//
// Syntax:
//           g = L.gradient(i, j);
//
// Inputs:
//           L - a level set of dimension n with m constraints
//           i - the constraint, 0-based, 0 <= i < m
//           j - the state, 0-based, 0 <= j < n
//
// Outputs:
//           g - the expression of d f_i / d x_j
//
// See also: fun_han, tighten_domain

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of LevelSet, split from level_set.cpp
// CORA.cpp: coracpp/levelSet/functions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/sets/level_set/level_set.h"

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
        CORA_FAIL(Error::wrong_value, "the constraint " + std::to_string(i) + " and state " +
                                          std::to_string(j) + " must lie in " +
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
