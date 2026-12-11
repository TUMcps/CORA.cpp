// nonlinear_sys - the linear system x' = A x as a nonlinear system
//
//           x' = f(x) = A x
//
// The dynamics are written on the symbolic states, f_i(x) = sum_j A_ij x_j. A nonlinear system has
// no inputs and no output map, so only a system without B and with C absent or the identity
// converts. Raises Error::not_supported if A is a batch of matrices, the system has B, or C is not
// the identity.
//
// Syntax:
//           NonlinearSys sys2 = sys.nonlinear_sys();
//
// Inputs:
//           sys - a linear system without B, A a single matrix (n, n)
//
// Outputs:
//           sys2 - the nonlinear system x' = A x of dimension n
//
// See also: cont_dynamics/nonlinear_sys/nonlinear_sys.h

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/nonlinearSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cont_dynamics/linear_sys/private/priv.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The dynamics f_i(x) = sum_j A_ij x_j on the symbolic states.
VectorField aux_dynamics(const Tensor &A, int64_t n) {
    const std::vector<double> a = A.data();
    return [n, a](const std::vector<Expr> &x) {
        std::vector<Expr> out;
        for (int64_t i = 0; i < n; ++i) {
            Expr row(0.0);
            for (int64_t j = 0; j < n; ++j) {
                row = row + Expr(a[i * n + j]) * x[j];
            }
            out.push_back(row);
        }
        return out;
    };
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::nonlinear_sys are wrong.
void aux_check_inputs(const LinearSys &self, const std::optional<Tensor> &B,
                      const std::optional<Tensor> &C) {
    // the dense A: a system built from a SparseMatrix has none stored, so ask the accessor
    if (!(self.A().ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("nonlinear_sys: it supports a single system, not a batch of "
                              "matrices A"));
    }
    if (!(!B)) {
        CORA_FAIL(Error::not_supported,
                  std::string("nonlinear_sys: a system with inputs does not convert; NonlinearSys "
                              "has no inputs"));
    }
    if (!(!C || priv_is_identity(*C))) {
        CORA_FAIL(Error::not_supported,
                  std::string("nonlinear_sys: an output matrix C other than the identity does not "
                              "convert; NonlinearSys has no output map"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinearSys LinearSys::nonlinear_sys() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, B_, C_);
    }

    // 1. the dynamics of the linear system on the symbolic states
    const VectorField f = aux_dynamics(A(), dim());
    // 2. the nonlinear system
    return NonlinearSys(f, dim());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
