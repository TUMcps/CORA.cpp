// polynomialization_adaptive - the adaptive "polynomialization" algorithm of NonlinearSys::reach
//
// As LinearizationAdaptive on polynomial zonotopes: step size and horizon are tuned from the
// abstraction error, the tensor order is 3 [1]. The constants are those of the paper (zeta_z is its
// reduction factor, redFactor). Choose it when no step size is known and Polynomialization is
// wanted.
//
// Syntax:
//           sys.reach(problem, alg::PolynomializationAdaptive{});
//
// Options:
//           zeta_z - the share of the width a reduction may add (redFactor); in (0, 1); default:
//             0.0001
//           decr_factor - the factor by which a step size is scaled down while tuning; in (0, 1);
//             default: 0.9
//           zeta_phi - the step size gain per order (0, 1, 2); three entries; default: {0.80, 0.75,
//             0.63}
//           d_h_used - the share of zeta_z the step size tuning counts per reduction; in (0, 1];
//             default: 0.3
//           taylor_terms - the least order of the Taylor series of the linear step; >= 1; default:
//             10
//           max_dep_gen_order - the sets keep at most this order * n dependent generators; >= 1;
//             default: 50
//           max_poly_zono_ratio - above this ratio of the independent volume: restructure; > 0;
//             default: 0.05
//           fuel - the bound of every loop that has no other end; >= 1; default: 10000
//
// See also: nonlinear_sys.h, polynomialization.h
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

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <tuple>
#include <vector>

namespace cora::dynamics {
class NonlinearSys;
}

namespace cora::dynamics::alg {
/// The algorithm "poly-adaptive" [Wetzlinger et al., NAHS 2022] on polynomial zonotopes: step size
/// and horizon are tuned from the abstraction error, the tensor order is 3. The constants are those
/// of the paper: zeta_z is its reduction factor (redFactor).
struct PolynomializationAdaptive {
    double zeta_z = 0.0001;   ///< the share of the width a reduction may add (redFactor)
    double decr_factor = 0.9; ///< the factor by which a step size is scaled down while tuning
    std::vector<double> zeta_phi{0.80, 0.75, 0.63}; ///< the step size gain per order (0, 1, 2)
    double d_h_used = 0.3;      ///< the share of zeta_z the step size tuning counts per reduction
    int taylor_terms = 10;      ///< the least order of the Taylor series of the linear step
    int max_dep_gen_order = 50; ///< the sets keep at most this order * n dependent generators
    double max_poly_zono_ratio = 0.05; ///< above this ratio of the independent volume: restructure
    int fuel = 10000;                  ///< the bound of every loop that has no other end

    // the name and the fields, for the algorithm tables of Python and the checks
    static constexpr const char *name = "polynomialization_adaptive";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "PolynomializationAdaptive";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::PolynomializationAdaptive";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("zeta_z", &PolynomializationAdaptive::zeta_z, options::open_range(0.0, 1.0)),
            field("decr_factor", &PolynomializationAdaptive::decr_factor,
                  options::open_range(0.0, 1.0)),
            field("zeta_phi", &PolynomializationAdaptive::zeta_phi, options::entries(3)),
            field("d_h_used", &PolynomializationAdaptive::d_h_used,
                  options::range(0.0, 1.0).but({.min_open = true})),
            field("taylor_terms", &PolynomializationAdaptive::taylor_terms, options::taylor_terms),
            field("max_dep_gen_order", &PolynomializationAdaptive::max_dep_gen_order,
                  options::at_least(1)),
            field("max_poly_zono_ratio", &PolynomializationAdaptive::max_poly_zono_ratio,
                  options::positive().but({.finite = false})),
            field("fuel", &PolynomializationAdaptive::fuel, options::fuel));
    }

    /// The steps of the algorithm on `sys` from the initial set (and the input set) of `problem`.
    /// The steps refer to `sys` and `problem`, which must outlive them.
    Steps<sets::PolyZonotope> start(const NonlinearSys &sys,
                                    const ReachProblem<sets::PolyZonotope> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
