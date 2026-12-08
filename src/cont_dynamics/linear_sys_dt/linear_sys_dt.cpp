// linear_sys_dt - the constructors of a discrete-time linear system
//
//           x(k+1) = A x(k) + B u(k) + c + E w(k),   y(k) = C x(k) + D u(k) + k + F v(k)
//
// The system is checked against its matrices. Offsets may be given as columns; they are kept as
// vectors.
//
// Syntax:
//           LinearSysDT sys(A, time_step);
//           LinearSysDT sys(A, B, c, C, D, k, E, F, time_step);
//
// Inputs:
//           A - state matrix (n, n)
//           B - input matrix (n, m); default: none, no inputs
//           c - offset of the state (n), or a column (n, 1); default: zero
//           C - output matrix (p, n); default: none, the identity
//           D - feedthrough matrix (p, m); default: none, zero
//           k - offset of the output (p), or a column (p, 1); default: zero
//           E - disturbance matrix (n, r); default: none, no disturbance
//           F - noise matrix (p, s); default: none, no noise
//           time_step - the sampling time, positive and finite
//
// Outputs:
//           sys - the system; an absent matrix stays absent and the operations read it as stated
//             above
//
// Errors:
//           Error::wrong_input_in_constructor - A is not square, B or E have not the n rows of A, C
//             has
//             not its n columns, D has not the rows of C (of A without C) and the columns of B, c
//               has not
//             the length of A, k not that of the output, F not the rows of C, or time_step is not
//               positive
//             and finite
//
// See also: simulate, reach

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSysDT/linearSysDT.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shape of a matrix in a message, "(r, c)".
std::string aux_shape(const Tensor &M) {
    std::string out = "(";
    for (int64_t i = 0; i < M.ndim(); ++i) {
        out += (i ? ", " : "") + std::to_string(M.shape()[i]);
    }
    return out + ")";
}

/// An offset as a vector: (n) or (n, 1) become (n).
std::optional<Tensor> aux_vector(std::optional<Tensor> v) {
    if (!v || v->ndim() != 2 || v->shape()[1] != 1) {
        return v;
    }
    return v->reshape(Shape{v->shape()[0]});
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSysDT::LinearSysDT are wrong.
void aux_check_inputs(const Tensor &A_, double time_step_, const std::optional<Tensor> &C_,
                      const std::optional<Tensor> &B_, const std::optional<Tensor> &c_,
                      const std::optional<Tensor> &E_, const std::optional<Tensor> &D_,
                      const std::optional<Tensor> &k_, const std::optional<Tensor> &F_) {
    const auto fail = [](const std::string &what) {
        return [what] { return "linearSysDT: " + what; };
    };
    if (!(A_.defined() && A_.ndim() == 2 && A_.shape()[0] == A_.shape()[1])) {
        CORA_FAIL(Error::wrong_input_in_constructor, (fail("A must be a square matrix (n, n)"))());
    }
    if (!(time_step_ > 0 && std::isfinite(time_step_))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  (fail("the sampling time must be positive"))());
    }
    const int64_t n = A_.ndim() == 2 ? A_.shape()[0] : 0;
    const int64_t p = C_ ? (C_->ndim() == 2 ? C_->shape()[0] : -1) : n;
    // the matrices of the states, then those of the outputs
    if (!(!B_ || (B_->ndim() == 2 && B_->shape()[0] == n))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "linearSysDT: B must have the n rows of A, got " + aux_shape(*B_));
    }
    if (!(!c_ || (c_->ndim() == 1 && c_->shape()[0] == n))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  (fail("the offset c must be a vector of the length of A"))());
    }
    if (!(!E_ || (E_->ndim() == 2 && E_->shape()[0] == n))) {
        CORA_FAIL(Error::wrong_input_in_constructor, (fail("E must have the n rows of A"))());
    }
    if (!(!C_ || (C_->ndim() == 2 && C_->shape()[1] == n))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "linearSysDT: C must have the n columns of A, got " + aux_shape(*C_));
    }
    if (!(!D_ ||
          (D_->ndim() == 2 && D_->shape()[0] == p && (!B_ || D_->shape()[1] == B_->shape()[1])))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  (fail("D must have the rows of C and the columns of B"))());
    }
    // the offset and the noise of the outputs
    if (!(!k_ || (k_->ndim() == 1 && k_->shape()[0] == p))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  (fail("the offset k must be a vector of the output dimension"))());
    }
    if (!(!F_ || (F_->ndim() == 2 && F_->shape()[0] == p))) {
        CORA_FAIL(Error::wrong_input_in_constructor, (fail("F must have the rows of C"))());
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearSysDT::LinearSysDT(Tensor A, double time_step)
    : LinearSysDT(std::move(A), std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                  std::nullopt, std::nullopt, std::nullopt, time_step) {}

LinearSysDT::LinearSysDT(Tensor A, std::optional<Tensor> B, std::optional<Tensor> c,
                         std::optional<Tensor> C, std::optional<Tensor> D, std::optional<Tensor> k,
                         std::optional<Tensor> E, std::optional<Tensor> F, double time_step)
    : A_(std::move(A)), B_(std::move(B)), c_(aux_vector(std::move(c))), C_(std::move(C)),
      D_(std::move(D)), k_(aux_vector(std::move(k))), E_(std::move(E)), F_(std::move(F)),
      time_step_(time_step) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A_, time_step_, C_, B_, c_, E_, D_, k_, F_);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
