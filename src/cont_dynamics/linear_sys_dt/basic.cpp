// basic - the small functions of LinearSysDT: accessors and shape queries
//
// See also: linear_sys_dt

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"

#include <cmath>
#include <utility>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// ========================================  input_dim  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

/// The number m of inputs (0 without B and D).
int64_t LinearSysDT::input_dim() const {
    if (B_) {
        return B_->shape()[1];
    }
    return D_ ? D_->shape()[1] : 0;
}


// =======================================  output_dim  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

/// The number p of outputs.
int64_t LinearSysDT::output_dim() const { return C_ ? C_->shape()[0] : dim(); }


// =====================================  disturbance_dim  ==================================== //
// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

/// The number r of disturbances (0 without E).
int64_t LinearSysDT::disturbance_dim() const { return E_ ? E_->shape()[1] : 0; }


// ========================================  noise_dim  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

/// The number s of noise inputs (0 without F).
int64_t LinearSysDT::noise_dim() const { return F_ ? F_->shape()[1] : 0; }

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
