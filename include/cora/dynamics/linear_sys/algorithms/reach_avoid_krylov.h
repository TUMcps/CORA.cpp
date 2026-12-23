// reach_avoid_krylov - the Krylov support function algorithm of LinearSys::verify
//
// The support function of the reachable output set along the specification directions, from the
// Krylov subspace of each direction under A' [1], with the step halved until every halfspace holds.
// Choose it for systems of very high dimension (ARCH-COMP26 AFF RND04-06), where the other
// verification algorithms cannot form e^{A dt}. A halving to more than 2e7 steps
// (numerics::kKrylovMaxSteps) is not run: the specification is then not verified, with a warning.
//
// Syntax:
//           sys.verify(problem, specs, alg::ReachAvoidKrylov{.krylov_step = 50});
//
// Options:
//           time_step - the first step size; 0 is t_final / 1000; >= 0 and finite; default: 0
//           min_time_step - the step below which it gives up; positive and finite; default: 1e-10
//           taylor_terms - the order of the Taylor series of the curvature enlargement; >= 1;
//             default: 20
//           krylov_error - the tolerance of the error bound per window; >= 0 and finite; default:
//             1e-10
//           krylov_step - how much the order of a subspace grows per try; >= 1; default: 50
//
// See also: linear_sys.h, krylov.h
//
// References:
//    [1] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: ARCH-COMP26's rand04-06 call reachSuppFuncsKrylov, not in CORA v2026.1.0
// CORALean: ContDynamics/LinearSys/Operations/VerifyKrylovPassFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"
#include "cora/global/tensor/tolerance.h"

#include <tuple>

namespace cora::dynamics::alg {
/// The Krylov support function algorithm for high-dimensional systems (ARCH-COMP26 AFF RND04-06):
/// the support function of the reachable output set along the specification directions, from the
/// Krylov subspace of each direction under A', with the step halved until every halfspace holds.
struct ReachAvoidKrylov {
    double time_step = 0; ///< the first step size; 0 is t_final / 1000
    double min_time_step = numerics::kKrylovMinTimeStep; ///< the step below which it gives up
    int taylor_terms = 20; ///< the order of the Taylor series of the curvature enlargement
    double krylov_error = numerics::kKrylovError; ///< the tolerance of the error bound per window
    int krylov_step = 50; ///< how much the order of a subspace grows per try

    /// The name of the algorithm, "reach_avoid_krylov".
    static constexpr const char *name = "reach_avoid_krylov";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "ReachAvoidKrylov";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::ReachAvoidKrylov";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        // the options of the Python keywords
        return std::make_tuple(
            field("time_step", &ReachAvoidKrylov::time_step,
                  options::time_step.but({.doc = "the first step size; 0 is t_final / 1000",
                                          .min = 0,
                                          .min_open = false})),
            field("min_time_step", &ReachAvoidKrylov::min_time_step,
                  options::time_step.but({.doc = "the step below which the algorithm gives up"})),
            field("taylor_terms", &ReachAvoidKrylov::taylor_terms, options::taylor_terms),
            field("krylov_error", &ReachAvoidKrylov::krylov_error, options::krylov_error),
            field("krylov_step", &ReachAvoidKrylov::krylov_step, options::krylov_step));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
