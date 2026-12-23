// priv_bounds - the bounds of a range as host vectors
//
// See also: priv_bounds.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/expr/enclose

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_bounds.h"

#include "cora/global/expr.h"

#include <cmath>
#include <utility>
#include <vector>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

/// The host bounds of a range, for a decision on the values.
std::pair<std::vector<double>, std::vector<double>> priv_bounds(const Range &a) {
    // 1. the lower and the upper bounds as host vectors
    return {a.lo.data(), a.hi.data()};
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
