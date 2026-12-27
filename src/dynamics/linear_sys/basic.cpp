// basic - the small functions of LinearSys: accessors and shape queries
//
// See also: linear_sys

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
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


// ========================================  input_dim  ======================================= //
// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// The number m of inputs (0 without B and D).
int64_t LinearSys::input_dim_impl() const {
    if (B_) {
        return B_->shape()[1];
    }
    return D_ ? D_->shape()[1] : 0;
}


// =====================================  disturbance_dim  ==================================== //
// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// The number r of disturbances (0 without E).
int64_t LinearSys::disturbance_dim() const { return E_ ? E_->shape()[1] : 0; }


// ========================================  noise_dim  ======================================= //
// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// The number s of noise inputs (0 without F).
int64_t LinearSys::noise_dim() const { return F_ ? F_->shape()[1] : 0; }

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
