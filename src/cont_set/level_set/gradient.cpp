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
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of LevelSet, split from level_set.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/level_set/level_set.h"
#include "global/format.h"

#include <algorithm>
#include <unordered_set>

namespace cora {


// ===========================================  MAIN  =========================================== //

const Expr &LevelSet::gradient(int64_t i, int64_t j) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(i >= 0 && i < num_equations() && j >= 0 && j < dim(), Error::wrong_value, [&] {
        return "gradient: the constraint " + std::to_string(i) + " and state " + std::to_string(j) +
               " must lie in " + std::to_string(num_equations()) + " x " + std::to_string(dim());
    });
    // end of input checks ---

    return grad_[std::size_t(i)][std::size_t(j)];
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
