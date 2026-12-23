// lin_param_sys - the constructor of a linear parametric system
//
//           x' = A x + B u + c,   A in the matrix zonotope A
//
// Raises Error::wrong_input_in_constructor if A is not one square matrix zonotope (n, n), B has not
// the n rows of A, or c is not a vector (n).
//
// Syntax:
//           LinParamSys sys(A);
//           LinParamSys sys(A, B);
//           LinParamSys sys(A, B, c);
//           LinParamSys sys(A, B, c, type);
//
// Inputs:
//           A - the matrix zonotope of the possible system matrices, a square set (n, n)
//           B - the input matrix (n, m); optional, default: none
//           c - the constant offset (n); optional, default: 0
//           type - how the system matrix changes over time (optional): ParamType::constant
//             (default)   one fixed matrix of A for all times, the dependency of the powers is kept
//             ParamType::varying              a matrix of A that may change at every instant, the
//                                             powers are independent
//
// Outputs:
//           sys - the system x' = A x + B u + c with A in the matrix zonotope
//
// See also: reach, init_reach, post

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/linParamSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_param_sys/private/priv_one_param.h"
#include "global/format.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinParamSys::LinParamSys are wrong.
void aux_check_inputs(const Zonotope &A_, const std::optional<Tensor> &B_,
                      const std::optional<Tensor> &c) {
    // one square set of matrices, B with its rows and c a column of them
    if (!(A_.center().ndim() == 2 && A_.elem_rank() == 2 &&
          A_.center().size(-2) == A_.center().size(-1) && A_.center().size(-1) > 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "A must be one square matrix zonotope (n, n), got the "
                  "center shape " +
                      shape_text(A_.center().shape()));
    }
    // B has the rows of A, c is a vector of them
    const int64_t n = A_.center().size(-2);
    if (!(!B_ || (B_->ndim() == 2 && B_->shape()[0] == n))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "B must be a matrix (n, m) with the " + std::to_string(n) +
                      " rows of A, got the shape " + shape_text(B_->shape()));
    }
    if (!(!c || c->shape() == std::vector<int64_t>({n}))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "c must be a vector (n) with the " + std::to_string(n) +
                      " rows of A, got the shape " + shape_text(c->shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinParamSys::LinParamSys(Zonotope A, std::optional<Tensor> B, std::optional<Tensor> c,
                         ParamType type)
    : ContDynamics("LinParamSys"), A_(std::move(A)), B_(std::move(B)), type_(type) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A_, B_, c);
    }

    // 1. the offset c: given or zero
    c_ = c ? *c : A_.center().zeros_like({A_.center().size(-2)});
    // 2. no series of a step size yet
    one_param_cache_ = std::make_shared<LinParamOneCache>();
}

const std::shared_ptr<LinParamOneCache> &priv_one_param_cache(const LinParamSys &sys) {
    return sys.one_param_cache_;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
