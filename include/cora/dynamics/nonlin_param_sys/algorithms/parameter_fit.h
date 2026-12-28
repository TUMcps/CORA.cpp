// parameter_fit - the options of NonlinParamSys::estimate_parameter
//
//           min_p sum_k |x'_k - f(x_k, u_k, p)|^2  or  min_p sum_k |x_k - xhat_k(p)|^2
//
// The parameters of the least squared error of the derivatives of the data, by Levenberg-Marquardt
// with exact Jacobians; with multi_step then those of the least squared error of the states that
// Runge-Kutta steps from the first state of every trajectory predict.
//
// Syntax:
//           Tensor p = sys.estimate_parameter(trajectories, alg::ParameterFit{.multi_step = true});
//
// Options:
//           multi_step - whether the predictions over the whole trajectories are fit; default:
//           false max_iterations - the most Levenberg-Marquardt steps of each fit; >= 1; default:
//           100 initial - the start of the search, one value per parameter; empty: ones; default:
//           empty
//
// See also: nonlin_param_sys.h, simulation_fit.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinParamSys/estimateParameter.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>
#include <vector>

namespace cora::dynamics::alg {

/// The fit of the parameters of a nonlinear system to trajectories.
struct ParameterFit {
    bool multi_step = false;          ///< the error of the predicted states, not of the derivatives
    int max_iterations = 100;         ///< the most Levenberg-Marquardt steps of each fit
    std::vector<double> initial = {}; ///< the start of the search (q); empty: ones

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "ParameterFit";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::ParameterFit";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("multi_step", &ParameterFit::multi_step),
            field("max_iterations", &ParameterFit::max_iterations, options::max_iterations),
            field("initial", &ParameterFit::initial));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
