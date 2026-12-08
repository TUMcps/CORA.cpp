// basic - the small functions of Location: accessors and shape queries
//
// See also: location

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/hybrid_dynamics/location/location.h"

#include <cstdint>
#include <variant>


namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// ========================================  input_dim  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   09-November-2026
// Reviewed:      ---

/// The number of inputs of the flow (the columns of B, 0 without B; the inputs of f).
int64_t Location::input_dim() const {
    if (const auto *sys = std::get_if<NonlinearSys>(&flow_)) {
        return sys->input_dim();
    }
    return B() ? B()->shape().back() : 0;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
