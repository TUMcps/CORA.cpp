// linearization_adaptive - the adaptive "linearization" algorithm of NonlinearSys::reach
//
// Step size, tensor order (2 or 3) and horizon are tuned from the abstraction error [1]; only the
// constants of the tuning are options, and they are those of the paper (zeta_z is its reduction
// factor, redFactor). Choose it when no step size is known: it decides the step size itself.
//
// Syntax:
//           sys.reach(problem, alg::LinearizationAdaptive{});
//
// Options:
//           zeta_z - the share of the width a reduction may add (redFactor); in (0, 1); default:
//             0.0005
//           decr_factor - the factor by which a step size is scaled down while tuning; in (0, 1);
//             default: 0.9
//           zeta_phi - the step size gain per order (0, 1, 2); three entries; default: {0.85, 0.76,
//             0.68}
//           zeta_k - below this gain of the tensor order, the lower order is kept; in (0, 1);
//             default: 0.9
//           taylor_terms - the least order of the Taylor series of the linear step; >= 1; default:
//             10
//           zonotope_order - the order of Girard's reduction inside the linear step; >= 1; default:
//             1000
//           fuel - the bound of every loop that has no other end; >= 1; default: 10000
//           linear_step - the linear step of the linearized system; default: closed_form
//
// See also: nonlinear_sys.h, linearization.h
//
// References:
//    [1] L. Wetzlinger, M. Althoff, N. Kochdumper. "Adaptive parameter tuning for reachability
//        analysis of nonlinear systems", NAHS 2022.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/reach_adaptive.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/checks.h"
#include "cora/cont_dynamics/algorithms/linear_step.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"

#include <string>
#include <tuple>
#include <vector>

namespace cora::dynamics::alg {
/// The algorithm "lin-adaptive" [Wetzlinger et al., NAHS 2022]: step size, tensor order (2 or 3)
/// and horizon are tuned from the abstraction error. The constants are those of the paper:
/// zeta_z is its reduction factor (redFactor).
struct LinearizationAdaptive {
    double zeta_z = 0.0005;   ///< the share of the width a reduction may add (redFactor)
    double decr_factor = 0.9; ///< the factor by which a step size is scaled down while tuning
    std::vector<double> zeta_phi{0.85, 0.76, 0.68}; ///< the step size gain per order (0, 1, 2)
    double zeta_k = 0.9;       ///< below this gain of the tensor order, the lower order is kept
    int taylor_terms = 10;     ///< the least order of the Taylor series of the linear step
    int zonotope_order = 1000; ///< the order of Girard's reduction inside the linear step
    int fuel = 10000;          ///< the bound of every loop that has no other end
    LinearStep linear_step = LinearStep::closed_form; ///< the linear step of the linearized system

    // the name and the fields, for the algorithm tables of Python and the checks
    static constexpr const char *name = "linearization_adaptive";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("zeta_z", &LinearizationAdaptive::zeta_z),
                               field("decr_factor", &LinearizationAdaptive::decr_factor),
                               field("zeta_phi", &LinearizationAdaptive::zeta_phi),
                               field("zeta_k", &LinearizationAdaptive::zeta_k),
                               field("taylor_terms", &LinearizationAdaptive::taylor_terms),
                               field("zonotope_order", &LinearizationAdaptive::zonotope_order),
                               field("fuel", &LinearizationAdaptive::fuel),
                               field("linear_step", &LinearizationAdaptive::linear_step));
    }
    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of LinearizationAdaptive is out of its range.
inline void check_linearization_adaptive(const LinearizationAdaptive &o) {
    if (!(o.zeta_z > 0 && o.zeta_z < 1 && o.zeta_k > 0 && o.zeta_k < 1 && o.decr_factor > 0 &&
          o.decr_factor < 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("LinearizationAdaptive: zeta_z, zeta_k and decr_factor "
                              "must lie in (0, 1)"));
    }
    if (!(o.zeta_phi.size() == 3)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("LinearizationAdaptive: zeta_phi needs three entries"));
    }
    if (!(o.fuel >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("LinearizationAdaptive: fuel must be at least 1"));
    }
}

/// Refuses invalid values of the options.
inline void LinearizationAdaptive::validate() const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_linearization_adaptive(*this);
    }

    validate_order(taylor_terms, 1, "taylor_terms", "LinearizationAdaptive");
    validate_order(zonotope_order, 1, "zonotope_order", "LinearizationAdaptive");
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
