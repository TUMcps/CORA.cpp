// priv_is_matrix - a helper of the functions of NonlinearSys that several files share
//
// See also: priv_is_matrix.h

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   10-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys/private/priv_is_matrix.h"

#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "global/format.h"

#include <algorithm>
#include <array>
#include <mutex>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

/// Whether x is a matrix (n, ...) whose number of columns is `columns` (any if negative).
bool priv_is_matrix(const Tensor &x, int64_t n, int64_t columns) {
    return x.defined() && x.shape().size() == 2 && x.shape()[0] == n &&
           (columns < 0 || x.shape()[1] == columns);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
