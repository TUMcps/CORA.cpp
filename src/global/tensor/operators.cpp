// operators - the output operator of a tensor
//
// Writes the text of tensor_print: the shape, then the values row by row.
//
// Syntax:
//           out << T;
//
// Inputs:
//           out - the output stream
//           T - a tensor (..., n, m) of any shape, on any backend
//
// Outputs:
//           out - the stream, after the text of T
//
// See also: tensor_print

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
