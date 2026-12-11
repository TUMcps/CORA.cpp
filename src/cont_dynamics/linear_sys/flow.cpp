// flow - the exact state of a linear system after a time under a constant input
//
// The flow of x' = A x + B u + c under a constant input u is exact: the state after the time tau
// is the upper block of exp([A, B u + c; 0, 0] tau) [x; 1]. The offset c is that of the location
// of a hybrid automaton; without one it is zero. The entry point is ContDynamics::flow.
//
// Syntax:
//           Tensor x1 = sys.flow(x, u, tau);
//           Tensor x1 = sys.flow(x, u, tau, offset);
//
// Inputs:
//           sys - a linear system with n states
//           x - the state (n)
//           u - the constant input (m); none: no input, which a system without B needs
//           tau - the time, any number
//           offset - the constant offset c of the vector field (n); optional, default: zero
//
// Outputs:
//           x1 - the state at the time tau (n)
//
// See also: dynamics, ContDynamics::flow

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the steps behind CORA's simulate of a location (ode45 there)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Tensor LinearSys::flow_impl(const Tensor &x, const std::optional<Tensor> &u, double tau,
                            const Tensor &offset) const {
    // 1. the number of states
    const int64_t n = dim();
    // 2. the constant part of the affine term: the offset, zero without one
    Tensor affine = offset.defined() ? offset : A().zeros_like(Shape{n});
    // 3. the input part B u of the affine term
    if (B_ && u) {
        affine = affine + B_->matmul(u->reshape(Shape{u->shape()[0], 1})).squeeze(-1);
    }
    // 4. the augmented matrix [A, B u + c; 0, 0], scaled by the time
    const Tensor top = Tensor::concat({A(), affine.reshape(Shape{n, 1})}, 1);
    const Tensor M = Tensor::concat({top, top.zeros_like(Shape{1, n + 1})}, 0) * tau;
    // 5. its exponential
    const Tensor E = M.expm();
    // 6. the state: the upper left block times x plus the last column
    return E.slice(0, 0, n).slice(1, 0, n).matmul(x.reshape(Shape{n, 1})).squeeze(-1) +
           E.slice(0, 0, n).slice(1, n, n + 1).squeeze(-1);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
