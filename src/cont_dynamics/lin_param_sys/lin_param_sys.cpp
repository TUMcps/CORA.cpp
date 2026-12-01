// lin_param_sys - the constructor of a linear parametric system, as CORA's linParamSys
//
// Syntax:
//           LinParamSys sys(A);   LinParamSys sys(A, B, c, ParamType::varying);
//
// Inputs:
//           A - the matrix zonotope of the system matrices (n, n)
//           B - the input matrix (n, m), optional
//           c - the constant offset (n, 1), optional (default 0)
//           type - ParamType::constant (CORA's 'constParam', default) or ParamType::varying
//
// Outputs:
//           sys - x' = A x + B u + c
//
// See also: reach, init_reach, post

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/linParamSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/lin_param_sys/lin_param_sys.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinParamSys::LinParamSys are wrong.
void aux_check_inputs(const Zonotope &A_) {
    // one square set of matrices, B with its rows and c a column of them
    if (!(A_.center().ndim() == 2 && A_.elem_rank() == 2 &&
          A_.center().size(-2) == A_.center().size(-1) && A_.center().size(-1) > 0))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "LinParamSys: A must be one square matrix zonotope (n, n), got the "
                  "center shape " +
                      shape_text(A_.center().shape()));
}

/// Raises if the inputs of LinParamSys::LinParamSys are wrong.
void aux_check_late(const std::optional<Tensor> &B_, int64_t n, const std::optional<Tensor> &c) {
    if (!(!B_ || (B_->ndim() == 2 && B_->shape()[0] == n)))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "LinParamSys: B must be a matrix (n, m) with the " + std::to_string(n) +
                      " rows of A, got the shape " + shape_text(B_->shape()));
    if (!(!c || c->shape() == std::vector<int64_t>({n})))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "LinParamSys: c must be a vector (n) with the " + std::to_string(n) +
                      " rows of A, got the shape " + shape_text(c->shape()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinParamSys::LinParamSys(Zonotope A, std::optional<Tensor> B, std::optional<Tensor> c,
                         ParamType type)
    : A_(std::move(A)), B_(std::move(B)), type_(type) {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(A_);

    const int64_t n = A_.center().size(-2);

    if (checks.on()) aux_check_late(B_, n, c);

    c_ = c ? *c : A_.center().zeros_like({n});
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
