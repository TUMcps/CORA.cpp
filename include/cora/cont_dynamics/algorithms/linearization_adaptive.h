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

#include "cora/cont_dynamics/algorithms/common_options.h"
#include "cora/cont_dynamics/algorithms/linear_step.h"
#include "cora/cont_dynamics/algorithms/steps.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/options.h"

#include <memory>
#include <optional>
#include <tuple>
#include <vector>

namespace cora::dynamics {
class NonlinearSys;
}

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

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "LinearizationAdaptive";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::LinearizationAdaptive";
    /// Marks an algorithm of the library: its system dispatches it itself, not through Custom.
    static constexpr bool built_in = true;

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("zeta_z", &LinearizationAdaptive::zeta_z, options::open_range(0.0, 1.0)),
            field("decr_factor", &LinearizationAdaptive::decr_factor,
                  options::open_range(0.0, 1.0)),
            field("zeta_phi", &LinearizationAdaptive::zeta_phi, options::entries(3)),
            field("zeta_k", &LinearizationAdaptive::zeta_k, options::open_range(0.0, 1.0)),
            field("taylor_terms", &LinearizationAdaptive::taylor_terms, options::taylor_terms),
            field("zonotope_order", &LinearizationAdaptive::zonotope_order,
                  options::zonotope_order),
            field("fuel", &LinearizationAdaptive::fuel, options::fuel),
            field("linear_step", &LinearizationAdaptive::linear_step));
    }

    /// The steps of the algorithm; what start returns.
    class Steps {
      public:
        /// The set before the first step.
        sets::Zonotope initial() const;
        /// The next step with the step size that the tuning chose, none at the end of the horizon.
        std::optional<Step<>> next();

      private:
        struct Impl;
        explicit Steps(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<Impl> impl_;
        friend struct LinearizationAdaptive;
    };

    /// The steps of the algorithm on `sys` from the initial set of `problem` to its t_final.
    Steps start(const NonlinearSys &sys, const ReachProblem<> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
