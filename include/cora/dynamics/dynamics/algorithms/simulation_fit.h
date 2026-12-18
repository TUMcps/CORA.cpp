// simulation_fit - the "opt" algorithm of the system identification
//
// The coefficients ([A c B] or of the templates) of the least squared error of the simulated
// trajectories, by Levenberg-Marquardt with exact Jacobians, from the fit of Dmd. Choose it when
// the fit of Dmd is not accurate enough over a long horizon.
//
// Syntax:
//           LinearSys::identify(trajectories, alg::SimulationFit{.max_iterations = 50});
//
// Options:
//           max_iterations - the most Levenberg-Marquardt steps; >= 1; default: 100
//
// See also: linear_sys.h, dmd.h
//
// References: none (the method is Levenberg-Marquardt on the simulation error)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/private/priv_identifyOpt.m
// CORA: contDynamics/@nonlinearSys/private/priv_identifyOpt.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {
/// The identification "opt": the coefficients ([A c B] or of the templates) of the least squared
/// error of the simulated trajectories, by Levenberg-Marquardt with exact Jacobians from the fit of
/// Dmd.
struct SimulationFit {
    int max_iterations = 100; ///< the most Levenberg-Marquardt steps

    /// The name of the algorithm, "opt".
    static constexpr const char *name = "opt";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "SimulationFit";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::SimulationFit";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("max_iterations", &SimulationFit::max_iterations, options::max_iterations));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
