// operators - the operators of Tensor
//
// See also: tensor

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdlib>
#include <ostream>

namespace cora {


// ===========================================  MAIN  =========================================== //

// =======================================  operator<<  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// Prints the tensor.
std::ostream &operator<<(std::ostream &out, const Tensor &t) { return tensor_print(out, t); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
