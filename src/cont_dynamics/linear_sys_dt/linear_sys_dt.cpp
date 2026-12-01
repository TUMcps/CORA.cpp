// linear_sys_dt - the constructors of LinearSysDT: the matrices checked against each other
//
// A is square; B, E have the rows of A; C has its columns; D has the rows of C (of A without C)
// and the columns of B; c has the length of A, k that of the output. Offsets may be columns
// (n, 1); they are kept as vectors. The sampling time is positive. CORA fills absent matrices
// with zeros (and C = 1); absent ones stay absent here, which the operations read as stated in
// the class header.
//
// Syntax:
//           LinearSysDT sys(A, dt);   LinearSysDT sys(A, B, c, C, D, k, E, F, dt);
//
// Inputs:
//           A (n, n), B (n, m), c (n), C (p, n), D (p, m), k (p), E (n, r), F (p, s), time_step
//
// Outputs:
//           sys - the system
//
// See also: simulate, reach

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSysDT/linearSysDT.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"

#include <cmath>
#include <utility>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shape of a matrix in a message, "(r, c)".
std::string aux_shape(const Tensor &M) {
    std::string out = "(";
    for (int64_t i = 0; i < M.ndim(); ++i) out += (i ? ", " : "") + std::to_string(M.shape()[i]);
    return out + ")";
}

/// An offset as a vector: (n) or (n, 1) become (n).
std::optional<Tensor> aux_vector(std::optional<Tensor> v) {
    if (!v || v->ndim() != 2 || v->shape()[1] != 1) return v;
    return v->reshape(Shape{v->shape()[0]});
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
    detail::Entry entry;
    const auto fail = [](const std::string &what) {
        return [what] { return "linearSysDT: " + what; };
    };
    CORA_CHECK(A_.defined() && A_.ndim() == 2 && A_.shape()[0] == A_.shape()[1],
               Error::wrong_input_in_constructor, fail("A must be a square matrix (n, n)"));
    CORA_CHECK(time_step_ > 0 && std::isfinite(time_step_), Error::wrong_input_in_constructor,
               fail("the sampling time must be positive"));
    const int64_t n = A_.ndim() == 2 ? A_.shape()[0] : 0;
    const int64_t p = C_ ? (C_->ndim() == 2 ? C_->shape()[0] : -1) : n;
    // the matrices of the states, then those of the outputs
    CORA_CHECK(!B_ || (B_->ndim() == 2 && B_->shape()[0] == n), Error::wrong_input_in_constructor,
               [&] { return "linearSysDT: B must have the n rows of A, got " + aux_shape(*B_); });
    CORA_CHECK(!c_ || (c_->ndim() == 1 && c_->shape()[0] == n), Error::wrong_input_in_constructor,
               fail("the offset c must be a vector of the length of A"));
    CORA_CHECK(!E_ || (E_->ndim() == 2 && E_->shape()[0] == n), Error::wrong_input_in_constructor,
               fail("E must have the n rows of A"));
    CORA_CHECK(
        !C_ || (C_->ndim() == 2 && C_->shape()[1] == n), Error::wrong_input_in_constructor,
        [&] { return "linearSysDT: C must have the n columns of A, got " + aux_shape(*C_); });
    CORA_CHECK(!D_ || (D_->ndim() == 2 && D_->shape()[0] == p &&
                       (!B_ || D_->shape()[1] == B_->shape()[1])),
               Error::wrong_input_in_constructor,
               fail("D must have the rows of C and the columns of B"));
    // the offset and the noise of the outputs
    CORA_CHECK(!k_ || (k_->ndim() == 1 && k_->shape()[0] == p), Error::wrong_input_in_constructor,
               fail("the offset k must be a vector of the output dimension"));
    CORA_CHECK(!F_ || (F_->ndim() == 2 && F_->shape()[0] == p), Error::wrong_input_in_constructor,
               fail("F must have the rows of C"));
}

int64_t LinearSysDT::input_dim() const {
    if (B_) return B_->shape()[1];
    return D_ ? D_->shape()[1] : 0;
}

int64_t LinearSysDT::output_dim() const { return C_ ? C_->shape()[0] : dim(); }

int64_t LinearSysDT::disturbance_dim() const { return E_ ? E_->shape()[1] : 0; }

int64_t LinearSysDT::noise_dim() const { return F_ ? F_->shape()[1] : 0; }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
