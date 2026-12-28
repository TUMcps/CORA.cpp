// nonlinear_sys - the linear system x' = A x + B u + c as a nonlinear system
//
//           x' = f(x, u) = A x + B u + c
//
// The dynamics are written on the symbolic states and inputs, f_i = sum_j A_ij x_j + sum_j B_ij u_j
// + c_i. A nonlinear system has no output map, no disturbance and no noise, so a system whose
// output is not the state, or with E or F, does not convert (make w an input, with the matrix [B
// E]). Raises Error::not_supported for such a system or if A is a batch of matrices.
//
// Syntax:
//           NonlinearSys sys2 = sys.nonlinear_sys();
//
// Inputs:
//           sys - a linear system with the output y = x, without E and F, A a single matrix (n, n)
//
// Outputs:
//           sys2 - the nonlinear system x' = A x + B u + c of dimension n with the m inputs of B
//
// See also: dynamics/nonlinear_sys/nonlinear_sys.h

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/nonlinearSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/dynamics/private/priv_linear_terms.h"
#include "dynamics/linear_sys/private/priv.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// Adds the terms w[j] x[j] of one row to the sum e.
Expr aux_add_row(Expr e, const std::vector<double> &w, std::size_t at, const std::vector<Expr> &x) {
    for (std::size_t j = 0; j < x.size(); ++j) {
        e = e + Expr(w[at + j]) * x[j];
    }
    return e;
}

/// The dynamics f_i(x, u) = sum_j A_ij x_j + sum_j B_ij u_j + c_i on the symbolic states and
/// inputs.
InputVectorField aux_dynamics(const LinearSys &sys) {
    const std::vector<double> a = sys.A().data(),
                              b = sys.B() ? sys.B()->data() : std::vector<double>(),
                              c = sys.c() ? sys.c()->data() : std::vector<double>();
    return [a, b, c](const std::vector<Expr> &x, const std::vector<Expr> &u) {
        std::vector<Expr> out;
        for (std::size_t i = 0; i < x.size(); ++i) {
            Expr row = aux_add_row(Expr(0.0), a, i * x.size(), x);
            row = aux_add_row(row, b, i * u.size(), u);
            out.push_back(c.empty() ? row : row + Expr(c[i]));
        }
        return out;
    };
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if a term that NonlinearSys lacks is not zero.
void aux_check_absent(const std::optional<Tensor> &term, const std::string &name) {
    if (!priv_zero_term(term)) {
        CORA_FAIL(Error::not_supported, "a " + name + " does not convert; NonlinearSys has none");
    }
}

/// Raises if the inputs of LinearSys::nonlinear_sys are wrong.
void aux_check_inputs(const LinearSys &self) {
    // the dense A: a system built from a SparseMatrix has none stored, so ask the accessor
    if (!(self.A().ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single system, not a batch of "
                                                    "matrices A"));
    }
    if (!(!self.C() || priv_is_identity(*self.C()))) {
        CORA_FAIL(Error::not_supported,
                  std::string("an output matrix C other than the identity does not "
                              "convert; NonlinearSys has no output map"));
    }
    aux_check_absent(self.D(), "feedthrough D");
    aux_check_absent(self.k(), "output offset k");
    aux_check_absent(self.E(), "disturbance matrix E");
    aux_check_absent(self.F(), "noise matrix F");
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinearSys LinearSys::nonlinear_sys() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the dynamics of the linear system on the symbolic states and inputs
    const InputVectorField f = aux_dynamics(*this);
    // 2. the nonlinear system without inputs
    if (input_dim() == 0) {
        return NonlinearSys([f](const std::vector<Expr> &x) { return f(x, {}); }, dim());
    }
    // 3. the nonlinear system with the inputs of B
    return NonlinearSys(f, dim(), input_dim());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
