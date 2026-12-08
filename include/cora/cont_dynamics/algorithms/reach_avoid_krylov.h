// reach_avoid_krylov - the Krylov support function algorithm of LinearSys::verify
//
// The support function of the reachable output set along the specification directions, from the
// Krylov subspace of each direction under A' [1], with the step halved until every halfspace holds.
// Choose it for systems of very high dimension (ARCH-COMP26 AFF RND04-06), where the other
// verification algorithms cannot form e^{A dt}.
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
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: ARCH-COMP26's rand04-06 call reachSuppFuncsKrylov, not in CORA v2026.1.0
// CORALean: ContDynamics/LinearSys/Operations/VerifyKrylovPassFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/checks.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <string>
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

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        // the options of the Python keywords
        return std::make_tuple(field("time_step", &ReachAvoidKrylov::time_step),
                               field("min_time_step", &ReachAvoidKrylov::min_time_step),
                               field("taylor_terms", &ReachAvoidKrylov::taylor_terms),
                               field("krylov_error", &ReachAvoidKrylov::krylov_error),
                               field("krylov_step", &ReachAvoidKrylov::krylov_step));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of ReachAvoidKrylov is out of its range.
inline void check_reach_avoid_krylov(const ReachAvoidKrylov &o) {
    if (!(o.time_step >= 0 && o.time_step < 1e300)) {
        CORA_FAIL(Error::wrong_value, "ReachAvoidKrylov: time_step must be nonnegative, got " +
                                          std::to_string(o.time_step));
    }
    if (!(o.krylov_error >= 0 && o.krylov_error < 1e300)) {
        CORA_FAIL(Error::wrong_value,
                  "ReachAvoidKrylov: krylov_error must be nonnegative and finite, got " +
                      std::to_string(o.krylov_error));
    }
}

/// Refuses invalid values of the options.
inline void ReachAvoidKrylov::validate() const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_reach_avoid_krylov(*this);
    }

    // the step, the orders and the error
    validate_time_step(min_time_step, "ReachAvoidKrylov");
    validate_order(taylor_terms, 1, "taylor_terms", "ReachAvoidKrylov");
    validate_order(krylov_step, 1, "krylov_step", "ReachAvoidKrylov");
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
