// priv_is_matrix - a helper of the functions of NonlinearSys that several files share
//
// Syntax:
//           bool is = priv_is_matrix(x, n, columns);
//
// Inputs:
//           x - the tensor to test (n, ...)
//           n - the number of rows
//           columns - the number of columns, any if negative
//
// Outputs:
//           is - whether x is a matrix (n, ...) with that number of columns
//
// See also: priv_is_matrix.h

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   10-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys/private/priv_is_matrix.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>


namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

/// Whether x is a matrix (n, ...) whose number of columns is `columns` (any if negative).
bool priv_is_matrix(const Tensor &x, int64_t n, int64_t columns) {
    // 1. a defined matrix with n rows and the columns asked for
    return x.defined() && x.shape().size() == 2 && x.shape()[0] == n &&
           (columns < 0 || x.shape()[1] == columns);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
