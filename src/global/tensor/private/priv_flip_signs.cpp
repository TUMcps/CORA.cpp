// priv_flip_signs - the signs that make a tensor nonnegative
//
// Syntax:
//           Tensor s = priv_flip_signs(x);
//
// Inputs:
//           x - the values (...)
//
// Outputs:
//           s - -1 where x < 0, else 1 (...)
//
// See also: priv_flip_signs.h

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_flip_signs.h"

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

/// The signs -1 and 1 that make x nonnegative: -1 where x < 0, else 1.
Tensor priv_flip_signs(const Tensor &x) {
    // 1. 1 - 2 [x < 0]
    return x.scalar_op(Tensor::Binary::less, 0.0) * -2.0 + 1.0;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
