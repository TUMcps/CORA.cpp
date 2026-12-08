// error_solution_adaptive - the adaptive error of the input solution, as CORA's
//
// Sums the series of A^i dt^(i+1)/(i+1)! applied to Vdyn term by term and cuts it where a further
// term gains less than zeta_tabs of the largest radius (or at a given order); the remainder of
// the series is added as a box. With Vstat, the static input adds the integral of e^{A t}.
//
// Syntax:
//           Zonotope R = sys.error_solution_adaptive(Vdyn, Vstat, time_step, zeta_tabs);
//           sys.error_solution_adaptive(Vdyn, std::nullopt, time_step, zeta_tabs, 4);
//
// Inputs:
//           Vdyn - the time-varying part (zonotope of the dimension of A)
//           Vstat - the constant part, or none
//           time_step - step size, positive
//           zeta_tabs - the smallest relative gain that keeps the series going, in [0, 1)
//           taylor_terms - stop at this order (at least 2) instead of by the gain
//
// Outputs:
//           R - the error set
//
// See also: particular_solution_time_varying, expm_remainder

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/errorSolution_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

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


/// The series of the dynamic part: the terms A^eta dt^(eta+1) / (eta+1)! summed until the radius
/// of the sum stops growing (zeta_tabs), or up to taylor_terms; with the sum of the matrices and
/// of the powers of |A| of the remainder.
struct Series {
    Zonotope AVsum;
    Tensor Asum, M;
};
Series aux_series(const LinearSys &sys, const Zonotope &Vdyn, double time_step, double zeta_tabs,
                  const std::optional<int> &taylor_terms) {
    TaylorLinSys taylor(sys.A());
    const Tensor Aabs = sys.A().abs();
    // the series so far: the sum of the terms, the powers of |A| of the remainder, the radii
    Zonotope AVsum = Vdyn * time_step;
    Tensor Asum = sys.A().eye_like() * time_step, M = sys.A().eye_like(),
           Aabs_power = sys.A().eye_like();
    Tensor radius = aux_radius(AVsum), critical;
    double former = 0;
    for (int eta = 1;; ++eta) {
        Aabs_power = Aabs_power.matmul(Aabs);
        const double dt_over_fac = taylor.dtoverfac(time_step, eta);
        M = M + Aabs_power * dt_over_fac;
        const Tensor term = taylor.Apower(eta) * taylor.dtoverfac(time_step, eta + 1);
        const Zonotope AV = Vdyn.linear_map(term);
        AVsum = AVsum.plus(AV);
        Asum = Asum + term;
        radius = radius + aux_radius(AV);
        if (eta == 1) {
            // the coordinate that the gain is measured at is the largest after the first term
            critical = radius.argmax(-2, true);
            former = aux_entry(radius, critical);
            continue;
        }
        const double gain = 1 - former / aux_entry(radius, critical);
        const bool stop = taylor_terms ? eta == *taylor_terms : (gain < zeta_tabs || former == 0);
        if (stop) {
            return {AVsum, Asum, M};
        }
        former = aux_entry(radius, critical);
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::error_solution_adaptive are wrong.
void aux_check_inputs(const LinearSys &self, const Zonotope &Vdyn,
                      const std::optional<Zonotope> &Vstat, double time_step, double zeta_tabs,
                      const std::optional<int> &taylor_terms) {
    self.validate_step("error_solution_adaptive", Vdyn, time_step, 1);
    if (!(!Vstat || Vstat->dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("error_solution_adaptive: Vstat must have the dimension of A"));
    }
    if (!(zeta_tabs >= 0 && zeta_tabs < 1 && (!taylor_terms || *taylor_terms >= 2))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("error_solution_adaptive: needs zeta_tabs in [0, 1) and "
                              "taylor_terms of at least 2"));
    }
    if (!(self.A().ndim() == 2)) {
        CORA_FAIL(
            Error::not_supported,
            std::string("error_solution_adaptive: it supports a single system, not a batch of "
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

    // 1. the series of the dynamic part, until its radius stops growing
    const Series s = aux_series(*this, Vdyn, time_step, zeta_tabs, taylor_terms);
    // 2. the remainder of the series past the last term
    const Tensor W = ((A().abs() * time_step).expm() - s.M).abs();
    // 3. its box
    const Interval E = Interval::matrix(W * -1.0, W);
    // 4. the dynamic part with the remainder
    const Zonotope dynamic = s.AVsum.plus(Vdyn.linear_map(E) * time_step);
    // 5. without a static part, the dynamic part is the solution
    if (!Vstat) {
        return dynamic;
    }
    // 6. the integral of the static part, with the remainder
    const Interval integral =
        Interval::matrix(s.Asum + E.inf() * time_step, s.Asum + E.sup() * time_step);
    // 7. the solution with the static part
    return dynamic.plus(Vstat->linear_map(integral));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
