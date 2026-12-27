// linear_sys - the constructors of a linear system
//
//           x' = A x + B u + c + E w,   y = C x + D u + k + F v
//
// A sparse A is kept as it is; A() forms its dense matrix (like B) once, on first use, and the
// copies of the system share it. Raises Error::wrong_input_in_constructor if A is not square or a
// term does not fit it.
//
// Syntax:
//           LinearSys sys(A);
//           LinearSys sys(A, B);
//           LinearSys sys(A, B, C);
//           LinearSys sys(A, B, c, C);
//           LinearSys sys(A, B, c, C, D, k, E, F);
//           LinearSys sys(A_sparse, B);
//           LinearSys sys(A_sparse, B, C);
//           LinearSys sys(A_sparse, B, c, C, D, k, E, F);
//
// Inputs:
//           A - state matrix (..., n, n); a batch of matrices is a batch of systems
//           A_sparse - state matrix as a SparseMatrix (n, n), which needs B
//           B - input matrix (n, m); optional, default: no input of the state
//           c - offset of the state (n), or a column (n, 1); optional, default: zero
//           C - output matrix (p, n); optional, default: the identity
//           D - feedthrough matrix (p, m); optional, default: zero
//           k - offset of the output (p), or a column (p, 1); optional, default: zero
//           E - disturbance matrix (n, r); optional, default: no disturbance
//           F - noise matrix (p, s); optional, default: no noise
//
// Outputs:
//           sys - the system; an absent term stays absent and the operations read it as stated
//             above
//
// See also: reach, simulate, verify

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       02-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSys/linearSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/dynamics/private/priv_linear_terms.h"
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

/// Whether A is a square matrix (..., n, n).
bool aux_square(const Tensor &A) {
    const std::vector<int64_t> s = A.shape();
    return s.size() >= 2 && s[s.size() - 1] == s[s.size() - 2];
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::LinearSys are wrong.
void aux_check_inputs(const Tensor &A, const LinearTerms &terms) {
    if (!(A.defined() && aux_square(A))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "A must be a square matrix (..., n, n), got the shape " + shape_text(A.shape()));
    }
    priv_check_linear_terms(A.shape().back(), terms);
}

/// Raises if the inputs of LinearSys::LinearSys with a sparse A are wrong.
void aux_check_inputs(const SparseMatrix &A, const LinearTerms &terms) {
    if (!(A.rows() == A.cols())) {
        CORA_FAIL(Error::wrong_input_in_constructor, "A must be square, got " +
                                                         std::to_string(A.rows()) + " x " +
                                                         std::to_string(A.cols()));
    }
    priv_check_linear_terms(A.rows(), terms);
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearSys::LinearSys(Tensor A)
    : LinearSys(std::move(A), std::nullopt, std::nullopt, std::nullopt) {}

LinearSys::LinearSys(Tensor A, Tensor B, std::optional<Tensor> C)
    : LinearSys(std::move(A), std::optional(std::move(B)), std::nullopt, std::move(C)) {}

LinearSys::LinearSys(SparseMatrix A, Tensor B, std::optional<Tensor> C)
    : LinearSys(std::move(A), std::move(B), std::nullopt, std::move(C)) {}

LinearSys::LinearSys(Tensor A, std::optional<Tensor> B, std::optional<Tensor> c,
                     std::optional<Tensor> C, std::optional<Tensor> D, std::optional<Tensor> k,
                     std::optional<Tensor> E, std::optional<Tensor> F)
    : ContDynamics("LinearSys"), A_(std::move(A)), B_(std::move(B)), c_(priv_offset(std::move(c))),
      C_(std::move(C)), D_(std::move(D)), k_(priv_offset(std::move(k))), E_(std::move(E)),
      F_(std::move(F)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A_, {B_, c_, C_, D_, k_, E_, F_});
    }
}

LinearSys::LinearSys(SparseMatrix A, Tensor B, std::optional<Tensor> c, std::optional<Tensor> C,
                     std::optional<Tensor> D, std::optional<Tensor> k, std::optional<Tensor> E,
                     std::optional<Tensor> F)
    : ContDynamics("LinearSys"), A_sparse_(std::make_shared<const SparseMatrix>(std::move(A))),
      dense_A_(std::make_shared<DenseA>()), B_(std::move(B)), c_(priv_offset(std::move(c))),
      C_(std::move(C)), D_(std::move(D)), k_(priv_offset(std::move(k))), E_(std::move(E)),
      F_(std::move(F)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*A_sparse_, {B_, c_, C_, D_, k_, E_, F_});
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
