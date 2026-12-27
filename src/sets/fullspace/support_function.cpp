// support_function - the support function of the whole space
//
//           rho(d) = sup { d'x | x in R^n }
//
// It is Inf along every direction but the zero one, where it is 0. The zero direction differs from
// CORA (docs/cora-differences.md).
//
// Syntax:
//           rho = F.support_function(d);
//           rho = F.support_function(d, type);
//
// Inputs:
//           F - the whole space of dimension n
//           d - directions (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - Inf along a nonzero direction, 0 along the zero one, (...)
//
// See also: EmptySet::support_function, Interval::support_function

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/fullspace/fullspace.h"

#include <limits>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Fullspace::support_function_impl(const Tensor &d) const {
    // 1. max d'x over R^n is Inf unless d = 0; the largest |d_i| tells which
    const Tensor largest = d.abs().max(-1);

    // 2. infinity
    const double kInf = std::numeric_limits<double>::infinity();
    // 3. the support function
    return Tensor::where(largest.equal(largest.zeros_like()), largest,
                         largest.full_like(largest.shape(), kInf));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
