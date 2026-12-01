// basic - the small functions of SparseMatrix: accessors and shape queries
//
// See also: sparse_matrix

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"

#include <algorithm>
#include <numeric>
#include <string>

namespace cora {


// ===========================================  MAIN  =========================================== //

// ==========================================  dense  ========================================= //
// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   ---
// Reviewed:      ---

CORA_FROM_NUMBERS Tensor SparseMatrix::dense() const {
    return Tensor::from_data(host_dense(), {rows_, cols_});
}


// =======================================  dense_like  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   ---
// Reviewed:      ---

Tensor SparseMatrix::dense_like(const Tensor &like) const {
    return Tensor::like(like, host_dense(), {rows_, cols_});
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
