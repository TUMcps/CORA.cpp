// priv_is_matrix - a helper of the functions of NonlinDASys that several files share
//
// See also: priv_is_matrix.h

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlin_das_sys/private/priv_is_matrix.h"

#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"

#include <mutex>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

/// Whether x is a matrix (rows, ...) of `columns` columns (any if negative).
bool priv_is_matrix(const Tensor &x, int64_t rows, int64_t columns) {
    return x.defined() && x.shape().size() == 2 && x.shape()[0] == rows &&
           (columns < 0 || x.shape()[1] == columns);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
