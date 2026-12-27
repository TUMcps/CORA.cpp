// linear_sys_dt - the constructors of a discrete-time linear system
//
//           x(k+1) = A x(k) + B u(k) + c + E w(k),   y(k) = C x(k) + D u(k) + k + F v(k)
//
// The system is checked against its matrices. Offsets may be given as columns; they are kept as
// vectors. Raises Error::wrong_input_in_constructor if A is not square, B or E have not the n rows
// of A, C has not its n columns, D has not the rows of C (of A without C) and the columns of B, c
// has not the length of A, k not that of the output, F not the rows of C, or time_step is not
// positive and finite.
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
// See also: simulate, reach

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSysDT/linearSysDT.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/dynamics/private/priv_linear_terms.h"

#include <cmath>
#include <optional>
#include <utility>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSysDT::LinearSysDT are wrong.
void aux_check_inputs(const LinearSysDT &self) {
    const Tensor &A = self.A();
    if (!(A.defined() && A.ndim() == 2 && A.shape()[0] == A.shape()[1])) {
        CORA_FAIL(Error::wrong_input_in_constructor, "A must be a square matrix (n, n)");
    }
    if (!(self.time_step() > 0 && std::isfinite(self.time_step()))) {
        CORA_FAIL(Error::wrong_input_in_constructor, "the sampling time must be positive");
    }
    priv_check_linear_terms(A.shape()[0],
                            {self.B(), self.c(), self.C(), self.D(), self.k(), self.E(), self.F()});
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearSysDT::LinearSysDT(Tensor A, double time_step)
    : LinearSysDT(std::move(A), std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                  std::nullopt, std::nullopt, std::nullopt, time_step) {}

// NOLINTBEGIN(clones): the members of a system are those of LinearSys, one initialization each
LinearSysDT::LinearSysDT(Tensor A, std::optional<Tensor> B, std::optional<Tensor> c,
                         std::optional<Tensor> C, std::optional<Tensor> D, std::optional<Tensor> k,
                         std::optional<Tensor> E, std::optional<Tensor> F, double time_step)
    : DiscDynamics("LinearSysDT", time_step), A_(std::move(A)), B_(std::move(B)),
      c_(priv_offset(std::move(c))), C_(std::move(C)), D_(std::move(D)),
      k_(priv_offset(std::move(k))), E_(std::move(E)), F_(std::move(F)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }
}
// NOLINTEND(clones)

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
