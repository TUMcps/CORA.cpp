// dae_linearization_adaptive - the algorithm "dae_linearization_adaptive" of NonlinDASys::reach
//
// The steps of dae_linearization with a step size that is tuned per step, as in
// linearization_adaptive: a pass at a finite horizon measures how the linearization error scales,
// the step size minimizes the estimated error over that horizon, and both sets are reduced as far
// as zeta_z allows. Every step has the guarantee of a step of dae_linearization of that size.
//
// Syntax:
//           sys.reach(problem, alg::DaeLinearizationAdaptive{});
//
// Options:
//           zeta_z - the share of the width that a reduction may add; in (0, 1); default: 0.0005
//           decr_factor - the factor that scales a step size down; in (0, 1); default: 0.9
//           zeta_phi - the least gain of a shorter step per order of the error (3); default:
//             {0.85, 0.76, 0.68}
//           taylor_terms - the least order of the Taylor series; >= 1; default: 10
//           zonotope_order - the order of the sets inside a step; >= 1; default: 1000
//           fuel - the bound of every loop that has no other end; >= 1; default: 10000
//
// See also: dae_linearization.h, linearization_adaptive.h
//
// References:
//    [1] M. Wetzlinger, A. Kulmburg, M. Althoff. "Adaptive parameter tuning for reachability
//        analysis of nonlinear systems", HSCC 2021.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/reach_adaptive.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"

#include <tuple>
#include <vector>

namespace cora::dynamics {
class NonlinDASys;
struct DaeDecomposition;
} // namespace cora::dynamics

namespace cora::dynamics::alg {

/// The linearization of a differential-algebraic system with a step size tuned per step.
struct DaeLinearizationAdaptive {
    double zeta_z = 0.0005;   ///< the share of the width a reduction may add (redFactor)
    double decr_factor = 0.9; ///< the factor by which a step size is scaled down while tuning
    std::vector<double> zeta_phi{0.85, 0.76, 0.68}; ///< the step size gain per order (0, 1, 2)
    int taylor_terms = 10;     ///< the least order of the Taylor series of the linear step
    int zonotope_order = 1000; ///< the order of the sets inside a step
    int fuel = 10000;          ///< the bound of every loop that has no other end

    /// The name of the algorithm, "dae_linearization_adaptive".
    static constexpr const char *name = "dae_linearization_adaptive";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "DaeLinearizationAdaptive";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::DaeLinearizationAdaptive";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("zeta_z", &DaeLinearizationAdaptive::zeta_z, options::open_range(0.0, 1.0)),
            field("decr_factor", &DaeLinearizationAdaptive::decr_factor,
                  options::open_range(0.0, 1.0)),
            field("zeta_phi", &DaeLinearizationAdaptive::zeta_phi, options::entries(3)),
            field("taylor_terms", &DaeLinearizationAdaptive::taylor_terms, options::taylor_terms),
            field("zonotope_order", &DaeLinearizationAdaptive::zonotope_order,
                  options::zonotope_order),
            field("fuel", &DaeLinearizationAdaptive::fuel, options::fuel));
    }

    /// The steps on `sys` from `problem`, each with the algebraic variables; `sys` must outlive
    /// them. A decomposition has no effect.
    Steps<> start(const NonlinDASys &sys, const ReachProblem<> &problem,
                  const DaeDecomposition *decomposition) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
