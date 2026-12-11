// priv_canonical_input - the input of a linear system in canonical form
//
// x' = A x + B u with u in U becomes x' = A x + u' with u' in u_trans + GU [-1, 1]^k.
//
// Syntax:
//           CanonicalInput in = priv_canonical_input(sys, U);
//
// Inputs:
//           sys - linear system
//           U - input zonotope (checked by verify; without B it is zero)
//
// Outputs:
//           in - u_trans = B center(U) (n, 1); GU = B generators(U), (n, 0) if all are zero
//
// See also: priv_verify_ra_support_function, priv_verify_ra_zonotope

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: the part of the canonical form that verify uses, without building the system

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_verify.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>

using namespace cora::sets;

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The generators B G of the input set as columns, or `none` where there are none or all are zero.
Tensor aux_input_generators(const Tensor &B, const Zonotope &U, const Tensor &none) {
    if (U.nr_generators() == 0) {
        return none;
    }
    const Tensor GU = B.matmul(U.generators().matrix_transpose());
    // zero generators add no uncertainty; dropping them keeps the path without an input set
    return GU.abs().sum().item() != 0 ? GU : none;
}

} // namespace


// ===========================================  MAIN  =========================================== //

CanonicalInput priv_canonical_input(const LinearSys &sys, const Zonotope &U) {
    // 1. the state matrix and the number of states
    const Tensor &A = sys.A();
    const int64_t n = A.shape()[0];
    // 2. the system without an input: a zero constant input and no generator
    CanonicalInput in{A.zeros_like({n, 1}), Tensor::like(A, {}, {n, 0}), n,
                      sys.C() ? sys.C()->shape()[0] : n};
    // 3. a system without B has no input
    if (!sys.B()) {
        return in;
    }
    // 4. the constant input B c, as a column
    in.u_trans = sys.B()->matmul(U.center().expand_dims(-1));
    // 5. the generators B G as columns, where there are nonzero ones
    in.GU = aux_input_generators(*sys.B(), U, in.GU);
    // 6. the input in canonical form
    return in;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
