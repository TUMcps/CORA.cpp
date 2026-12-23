// priv_sqrt - the range of the square root
//
// Interval.sqrt at nearest: the upper bound is sqrt(a.hi), the lower one a.lo / sqrt(a.lo), which
// is 0 where sqrt(a.lo) is not above 0. Raises Error::out_of_domain where a.lo is below 0.
//
// Syntax:
//           Range r = priv_sqrt(a);
//
// Inputs:
//           a - the range of the operand (...)
//
// Outputs:
//           r - the range of its square root (...)
//
// See also: priv_sqrt.h

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/expr/enclose

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_sqrt.h"

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

Range priv_sqrt(const Range &a) {
    // 1. no enclosure where the operand can be negative
    for (const double l : a.lo.data()) {
        if (!(l >= 0)) {
            CORA_FAIL(Error::out_of_domain,
                      "an expression takes a real power of a range that is not positive; "
                      "the interval is too large for this dynamics");
        }
    }
    // 2. the root of the lower end, and a divisor that is safe where it is 0
    const Tensor root = a.lo.sqrt(), positive = root.zeros_like().less(root);
    const Tensor divisor = Tensor::where(positive, root, root.ones_like());
    // 3. a.lo / sqrt(a.lo) below, sqrt(a.hi) above
    return {Tensor::where(positive, a.lo.divide(divisor), root.zeros_like()), a.hi.sqrt()};
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
