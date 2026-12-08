// isequal - whether two linear systems have equal matrices
//
// The matrices A, B and C agree in their shape and entrywise up to tol; B must be present in both
// or in neither. Without C the output is the state, so an absent C equals C = I. The columns are
// compared in their order: two systems whose states are permuted are not equal
// (docs/cora-differences.md).
//
// Syntax:
//           bool res = sys.isequal(other);
//           bool res = sys.isequal(other, tol);
//           bool res = (sys == other);
//           bool res = (sys != other);
//
// Inputs:
//           sys - a linear system
//           other - a linear system
//           tol - the tolerance of the entries, absolute or relative; default: the repository
//             tolerance
//
// Outputs:
//           res - whether the systems are equal (== and != use the default tolerance)
//
// Errors:
//           Error::wrong_value - tol is negative or not a number
//
// See also: display

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/isequal.m
// CORA: contDynamics/@linearSys/eq.m
// CORA: contDynamics/@linearSys/ne.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether a and b have one shape and agree entrywise up to tol.
bool aux_same(const Tensor &a, const Tensor &b, double tol) {
    return std::vector<int64_t>(a.shape()) == std::vector<int64_t>(b.shape()) &&
           within_tol(a, b, tol).min().item() != 0;
}

/// Whether two optional matrices are both absent or equal.
bool aux_same(const std::optional<Tensor> &a, const std::optional<Tensor> &b, double tol) {
    return a.has_value() == b.has_value() && (!a || aux_same(*a, *b, tol));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::isequal are wrong.
void aux_check_inputs(const LinearSys &self, const Tol &tol_arg) {
    check_tol(tol_arg, self.A().dtype(), "isequal");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool LinearSys::isequal(const LinearSys &other, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg);
    }

    // 1. the tolerance as a number
    const double tol = resolve_tol(tol_arg, A().dtype());

    // 2. an absent output matrix is the identity
    const auto output = [](const LinearSys &s) {
        return s.C_ ? s.C_ : std::optional(s.A().eye_like());
    };
    // 3. all matrices agree
    return aux_same(A(), other.A(), tol) && aux_same(B_, other.B_, tol) &&
           aux_same(output(*this), output(other), tol);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
