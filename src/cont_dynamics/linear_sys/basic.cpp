// basic - the small functions of LinearSys: accessors and shape queries
//
// See also: linear_sys

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"

#include <mutex>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// ============================================  A  =========================================== //
// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   09-November-2026
// Reviewed:      ---

/// The dense A (formed on first use for a sparse system).
const Tensor &LinearSys::A() const {
    if (!A_sparse_) {
        return A_;
    }
    // the first caller forms the dense matrix; the others wait for it
    std::call_once(dense_A_->once, [this] { dense_A_->A = A_sparse_->dense_like(*B_); });
    return dense_A_->A;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
