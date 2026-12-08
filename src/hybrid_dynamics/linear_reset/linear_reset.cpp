// linear_reset - the constructor of a linear reset
//
//           x+ = A x + B u + c
//
// Raises Error::wrong_input_in_constructor if A is no matrix, B has other rows than A, or c is no
// vector with the rows of A.
//
// Syntax:
//           LinearReset reset(A);
//           LinearReset reset(A, B);
//           LinearReset reset(A, B, c);
//
// Inputs:
//           A - the state map (q, n), from the n states before the jump to the q states after it
//           B - the input map (q, m); optional, default: none, the input does not enter
//           c - the offset (q); optional, default: none, no offset
//
// Outputs:
//           reset - the reset x+ = A x + B u + c
//
// See also: linear_reset.h, evaluate

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   ---
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@linearReset/linearReset.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/hybrid_dynamics/linear_reset/linear_reset.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearReset::LinearReset are wrong.
void aux_check_inputs(const Tensor &A_, const std::optional<Tensor> &B_,
                      const std::optional<Tensor> &c_) {
    // A a matrix, B and c with its rows
    if (!(A_.defined() && A_.ndim() == 2)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "LinearReset: A must be a matrix (n+, n), got the shape " +
                      shape_text(A_.shape()));
    }
    const int64_t rows = A_.shape()[0];
    if (!(!B_ || (B_->ndim() == 2 && B_->shape()[0] == rows))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "LinearReset: B must be a matrix (n+, m) with the " + std::to_string(rows) +
                      " rows of A, got the shape " + shape_text(B_->shape()));
    }
    if (!(!c_ || c_->shape() == std::vector<int64_t>({rows}))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "LinearReset: c must be a vector (n+) with the " + std::to_string(rows) +
                      " rows of A, got the shape " + shape_text(c_->shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearReset::LinearReset(Tensor A, std::optional<Tensor> B, std::optional<Tensor> c)
    : A_(std::move(A)), B_(std::move(B)), c_(std::move(c)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A_, B_, c_);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
