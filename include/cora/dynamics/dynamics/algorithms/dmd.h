// dmd - the "dmd" algorithm of the system identification
//
// The least-squares fit of the next state (derivative, output) over the regressors ([x; 1; u] or
// the templates phi), one candidate per rank of their singular value decomposition; the candidate
// whose simulation fits the data best [1]. Choose it first: it needs no options and fits linear
// dynamics.
//
// Syntax:
//           LinearSys::identify(trajectories, alg::Dmd{});
//
// See also: linear_sys.h, simulation_fit.h
//
// References:
//    [1] J. L. Proctor, S. L. Brunton, J. N. Kutz. "Dynamic mode decomposition with control", SIAM
//        Journal on Applied Dynamical Systems 15(1), 2016, pp. 142-161.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/identify.m
// CORA: contDynamics/@linearSys/private/priv_identifyDMD.m
// CORA: contDynamics/@nonlinearSys/private/priv_identifyDMD.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <tuple>

namespace cora::dynamics::alg {
/// The identification "dmd" [4]: the least-squares fit of the next state (derivative, output) over
/// the regressors ([x; 1; u] or the templates phi), one candidate per rank of their singular value
/// decomposition; the candidate whose simulation fits the data best.
struct Dmd {
    /// The name of the algorithm, "dmd".
    static constexpr const char *name = "dmd";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "Dmd";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::Dmd";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() { return std::make_tuple(); }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
