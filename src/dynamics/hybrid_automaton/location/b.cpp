// b - the input matrix B of the flow of a location
//
// Syntax:
//           B = L.B();
//
// Inputs:
//           L - a location
//
// Outputs:
//           B - the input matrix of its linear flow (n, m), none if the flow has no input matrix or
//             is nonlinear
//
// See also: location

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Location, split from location.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"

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
