// error_solution_adaptive - the error that the inputs add over one step, cut off adaptively
//
//           R = sum_{i=0}^{k} A^i dt^(i+1)/(i+1)! Vdyn + [-W, W] dt Vdyn
//               + (integral_0^dt e^{A s} ds) Vstat
//
// The terms of the series are added to Vdyn one by one. Without taylor_terms the series is cut
// after the term where the sum of the generator lengths at the coordinate that was largest after
// the terms 0 and 1 grows by less than the fraction zeta_tabs (or has not grown at all), but not
// before ||A dt|| <= (k + 2) / 2 and the remainder is at most zeta_tabs; with taylor_terms it is
// cut after that term. The set has no zero generators; W = 2 ||A dt||^(k+1) / (k+1)! bounds the
// remainder. A single system. Raises Error::dimension_mismatch if Vdyn or Vstat is not of dimension
// n; Error::wrong_value if time_step <= 0, zeta_tabs is outside [0, 1), taylor_terms < 2 or ||A
// dt|| is too large for the remainder; Error::not_supported if A is a batch of matrices.
//
// Syntax:
//           Zonotope R = sys.error_solution_adaptive(Vdyn, Vstat, time_step, zeta_tabs);
//           Zonotope R = sys.error_solution_adaptive(Vdyn, Vstat, time_step, zeta_tabs,
//             taylor_terms);
//
// Inputs:
//           sys - a linear system, A a single matrix (n, n)
//           Vdyn - the time-varying part, a zonotope of dimension n
//           Vstat - the constant part, a zonotope of dimension n, or none
//           time_step - the step size dt, positive
//           zeta_tabs - the smallest relative gain that keeps the series going, in [0, 1)
//           taylor_terms - the order k at which the series is cut, at least 2; optional, default:
//             cut by zeta_tabs
//
// Outputs:
//           R - the error set, a zonotope of dimension n
//
// See also: particular_solution_time_varying, expm_remainder

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/errorSolution_adaptive.m
// CORALean: ContDynamics/LinearSys/Operations/ErrorSolutionAdaptiveFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "dynamics/linear_sys/private/priv_vectors.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"

#include <algorithm>
#include <optional>
#include <string>


using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sum of the lengths of the generators per coordinate (n, 1).
Tensor aux_radius(const Zonotope &Z) { return Z.generators().abs().sum(-2).expand_dims(-1); }

/// The value of r (n, 1) at the coordinate where `at` (1, 1) points.
double aux_entry(const Tensor &r, const Tensor &at) { return r.take_along_axis(at, -2).item(); }


/// The order of the series of the dynamic part: the terms are summed until the radius of the sum
/// stops growing (zeta_tabs) and the remainder applies and is at most zeta_tabs, or up to
/// taylor_terms.
int aux_order(const LinearSys &sys, const Zonotope &Vdyn, double time_step, double zeta_tabs,
              const std::optional<int> &taylor_terms) {
    TaylorLinSys taylor(sys.A());
    Tensor radius = aux_radius(Vdyn * time_step), critical;
    double former = 0;
    // ||A dt||, the largest row sum
    const double norm = sys.A().abs().sum(-1).max().item() * time_step;
    const int last = taylor_terms ? *taylor_terms : 150;
    if (!(2 * norm <= last + 2) || !(norm <= 30 || taylor_terms)) {
        CORA_FAIL(Error::wrong_value, "time_step is too large for the remainder of the series, "
                                      "||A time_step|| = " +
                                          std::to_string(norm));
    }
    double remainder = 2; // 2 norm^(k + 1) / (k + 1)! from k = -1
    for (int k = 0; k <= 1; ++k) {
        remainder *= norm / (k + 1);
    }
    for (int eta = 1;; ++eta) {
        remainder *= eta > 1 ? norm / (eta + 1) : 1.0;
        radius =
            radius +
            aux_radius(Vdyn.linear_map(taylor.Apower(eta) * taylor.dtoverfac(time_step, eta + 1)));
        if (eta == 1) {
            // the coordinate that the gain is measured at is the largest after the first term
            critical = radius.argmax(-2, true);
            former = aux_entry(radius, critical);
            continue;
        }
        const double gain = 1 - former / aux_entry(radius, critical);
        const bool enough =
            2 * norm <= eta + 2 && remainder <= std::max(zeta_tabs, machine_eps(sys.A().dtype()));
        const bool stop = taylor_terms
                              ? eta == *taylor_terms
                              : eta == last || (enough && (gain < zeta_tabs || former == 0));
        if (stop) {
            return eta;
        }
        former = aux_entry(radius, critical);
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::error_solution_adaptive are wrong.
void aux_check_inputs(const LinearSys &self, const Zonotope &Vdyn,
                      const std::optional<Zonotope> &Vstat, double time_step, double zeta_tabs,
                      const std::optional<int> &taylor_terms) {
    self.validate_step(Vdyn, time_step, 1);
    if (!(!Vstat || Vstat->dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, std::string("Vstat must have the dimension of A"));
    }
    if (!(zeta_tabs >= 0 && zeta_tabs < 1 && (!taylor_terms || *taylor_terms >= 2))) {
        CORA_FAIL(Error::wrong_value, std::string("needs zeta_tabs in [0, 1) and "
                                                  "taylor_terms of at least 2"));
    }
    if (!(self.A().ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single system, not a batch of "
                                                    "matrices A"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope LinearSys::error_solution_adaptive(const Zonotope &Vdyn,
                                            const std::optional<Zonotope> &Vstat, double time_step,
                                            double zeta_tabs,
                                            std::optional<int> taylor_terms) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Vdyn, Vstat, time_step, zeta_tabs, taylor_terms);
    }

    // 1. sets of tensors enter as sets of vectors
    if (Vdyn.tensor_elements() || (Vstat && Vstat->tensor_elements())) {
        return error_solution_adaptive(priv_vector(Vdyn),
                                       Vstat ? std::optional(priv_vector(*Vstat)) : Vstat,
                                       time_step, zeta_tabs, taylor_terms);
    }

    // 2. the order of the series, by the growth of the radius of its dynamic part
    const int eta = aux_order(*this, Vdyn, time_step, zeta_tabs, taylor_terms);
    // 3. CORALean's solution of that order: the series, its proven remainder and the static part
    return priv_error_solution_float(A(), time_step, eta, Vdyn, Vstat);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
