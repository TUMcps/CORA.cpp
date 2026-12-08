// expm - the default of the backend's matrix exponential
//
// Tensor::expm calls the backend: eigen uses Eigen's matrix exponential, libtorch matrix_exp (with
// a hand-written backward pass for the backend option ",custom_backward"), and lean raises
// Error::special_error, since the oracle's exponential is an interval Taylor series that no point
// function reproduces. A backend that does not override it gets this default, derived::expm: the
// scaling and squaring of Higham's method with a Pade approximant of degree 13.
//
// Syntax:
//           E = A.expm();
//
// Inputs:
//           A - square matrices (..., n, n)
//
// Outputs:
//           E - the matrix exponentials e^A (..., n, n)
//
// See also: derived_expm, matmul, solve

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor::Ptr Tensor::Impl::expm() const { return derived::expm(Tensor(self())).ptr(); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
