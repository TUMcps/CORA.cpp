// priv_batch_with - the shape of a tensor without its last axes, with axes appended
//
// Syntax:
//           Shape s = priv_batch_with(t, drop, append);
//
// Inputs:
//           t - the tensor (..., n)
//           drop - the number of last axes of t that are left out
//           append - the axes that follow
//
// Outputs:
//           s - the shape of the remaining axes of t, followed by append
//
// See also: priv_batch_with.h

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_batch_with.h"

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>

namespace cora {


// ===========================================  MAIN  =========================================== //

/// The axes of t but its last `drop`, followed by `append`.
Shape priv_batch_with(const Tensor &t, int drop, std::initializer_list<int64_t> append) {
    // 1. the shape that is built
    Shape s;
    // 2. the axes of t that stay
    for (int64_t d = 0; d + drop < t.ndim(); ++d) {
        s.push_back(t.shape()[d]);
    }
    // 3. the appended axes
    for (const int64_t a : append) {
        s.push_back(a);
    }
    // 4. the shape
    return s;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
