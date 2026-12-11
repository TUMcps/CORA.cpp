// linear_sys - the constructors of a linear system
//
//           x' = A x + B u,   y = C x
//
// A sparse A is kept as it is; A() forms its dense matrix (like B) once, on first use, and the
// copies of the system share it. Raises Error::wrong_input_in_constructor if A is not square, B has
// not the n rows of A, or C has not its n columns.
//
// Syntax:
//           LinearSys sys(A);
//           LinearSys sys(A, B);
//           LinearSys sys(A, B, C);
//           LinearSys sys(A_sparse, B);
//           LinearSys sys(A_sparse, B, C);
//
// Inputs:
//           A - state matrix (..., n, n); a batch of matrices is a batch of systems
//           A_sparse - state matrix as a SparseMatrix (n, n), which needs B
//           B - input matrix (n, m), a single matrix; default: none, x' = A x
//           C - output matrix (p, n), a single matrix; optional, default: none, y = x
//
// Outputs:
//           sys - the system x' = A x + B u, y = C x (without B: x' = A x; without C: y = x)
//
// See also: reach, simulate, verify

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSys/linearSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_dynamics/dynamics.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of aux_check_input_output are wrong.
void aux_check_inputs(const Tensor &B, int64_t n, const std::optional<Tensor> &C) {
    if (!(B.shape().size() == 2 && B.shape()[0] == n)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "LinearSys: B must be a matrix (n, m) with the n = " + std::to_string(n) +
                      " rows of A, got the shape " + shape_text(B.shape()));
    }
    if (!(!C || (C->shape().size() == 2 && C->shape()[1] == n))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "LinearSys: C must be a matrix (p, n) with the n = " + std::to_string(n) +
                      " columns of A, got the shape " + shape_text(C->shape()));
    }
}

/// The checks of B (n, m) and C (p, n) against the n states.
void aux_check_input_output(const Tensor &B, const std::optional<Tensor> &C, int64_t n) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(B, n, C);
    }
}

/// Whether A is a square matrix (..., n, n).
bool aux_square(const Tensor &A) {
    const std::vector<int64_t> s = A.shape();
    return s.size() >= 2 && s[s.size() - 1] == s[s.size() - 2];
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::LinearSys are wrong.
void aux_check_inputs(const Tensor &A_) {
    if (!(A_.defined() && aux_square(A_))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "LinearSys: A must be a square matrix (..., n, n), got the shape " +
                      shape_text(A_.shape()));
    }
}

/// Raises if the inputs of LinearSys::LinearSys are wrong.
void aux_check_system_matrices(const Tensor &A_) {
    // A square, B with the rows of A, C with its columns
    if (!(A_.defined() && aux_square(A_))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "LinearSys: A must be a square matrix (..., n, n), got the shape " +
                      shape_text(A_.shape()));
    }
}

/// Raises if the inputs of LinearSys::LinearSys are wrong.
void aux_check_inputs(const std::shared_ptr<const SparseMatrix> &A_sparse) {
    if (!(A_sparse->rows() == A_sparse->cols())) {
        CORA_FAIL(Error::wrong_input_in_constructor, "LinearSys: A must be square, got " +
                                                         std::to_string(A_sparse->rows()) + " x " +
                                                         std::to_string(A_sparse->cols()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// x' = A x: A square.
LinearSys::LinearSys(Tensor A) : ContDynamics("LinearSys"), A_(std::move(A)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A_);
    }
}

LinearSys::LinearSys(Tensor A, Tensor B, std::optional<Tensor> C)
    : ContDynamics("LinearSys"), A_(std::move(A)), B_(std::move(B)), C_(std::move(C)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_system_matrices(A_);
    }

    // 1. the input and output matrices against the states
    aux_check_input_output(*B_, C_, dim());
}

LinearSys::LinearSys(SparseMatrix A, Tensor B, std::optional<Tensor> C)
    : ContDynamics("LinearSys"), A_sparse_(std::make_shared<const SparseMatrix>(std::move(A))),
      dense_A_(std::make_shared<DenseA>()), B_(std::move(B)), C_(std::move(C)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A_sparse_);
    }

    // 1. the input and output matrices against the states
    aux_check_input_output(*B_, C_, dim());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
