// b - the B of Location
//
// Syntax:
//           res = L.b();
//
// Inputs:
//           -
//
// Outputs:
//           res - a std::optional<Tensor>
//
// See also: location

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Location, split from location.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/hybrid_dynamics/location/location.h"

#include <optional>
#include <type_traits>
#include <variant>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

const std::optional<Tensor> &Location::B() const {
    // 1. no input matrix for a nonlinear flow
    static const std::optional<Tensor> none;
    // 2. the input matrix of the flow
    return std::visit(
        [](const auto &f) -> const std::optional<Tensor> & {
            if constexpr (std::is_same_v<std::decay_t<decltype(f)>, NonlinearSys>) {
                return none;
            } else {
                return f.B();
            }
        },
        flow_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
