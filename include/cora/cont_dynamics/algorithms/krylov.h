// krylov - the "krylov" algorithm of LinearSys::reach, in Krylov subspaces
//
// The center and each generator of the initial set are propagated in their own Krylov subspace,
// restarted in windows; a window ends where the error bound of the subspace would exceed
// krylov_error [1]. The sets are the output's (y = C x), and A is only multiplied, so it may be
// sparse. Choose it for systems of very high dimension, where e^{A dt} cannot be formed.
//
// Syntax:
//           sys.reach(problem, alg::Krylov{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the order of the Taylor series of the curvature enlargement; >= 1;
//             default: 10
//           zonotope_order - the order the sets are reduced to per step; >= 1; default: 50
//           krylov_error - the tolerance of the error bound per window; >= 0 and finite; default:
//             1e-10
//           krylov_step - how much the order of a subspace grows per try; >= 1; default: 20
//
// See also: linear_sys.h, decomposition.h
//
// References:
//    [1] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_reach_krylov.m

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
/// The linear algorithm "krylov": the center and each generator of the initial set are propagated
/// in their own Krylov subspace, restarted in windows; a window ends where the error bound of the
/// subspace would exceed krylov_error. The sets are the output's.
struct Krylov {
    double time_step = 0;    ///< the step size, required
    int taylor_terms = 10;   ///< the order of the Taylor series of the curvature enlargement
    int zonotope_order = 50; ///< the order the sets are reduced to per step
    double krylov_error = numerics::kKrylovError; ///< the tolerance of the error bound per window
    int krylov_step = 20; ///< how much the order of a subspace grows per try

    /// The name of the algorithm, "krylov".
    static constexpr const char *name = "krylov";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &Krylov::time_step),
                               field("taylor_terms", &Krylov::taylor_terms),
                               field("zonotope_order", &Krylov::zonotope_order),
                               field("krylov_error", &Krylov::krylov_error),
                               field("krylov_step", &Krylov::krylov_step));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of Krylov is out of its range.
inline void check_krylov(const Krylov &o) {
    if (!(o.krylov_error >= 0 && o.krylov_error < 1e300)) {
        CORA_FAIL(Error::wrong_value, "Krylov: krylov_error must be nonnegative and finite, got " +
                                          std::to_string(o.krylov_error));
    }
}

/// Refuses invalid values of the options.
inline void Krylov::validate() const {
    validate_time_step(time_step, "Krylov");
    validate_order(taylor_terms, 1, "taylor_terms", "Krylov");
    validate_order(zonotope_order, 1, "zonotope_order", "Krylov");
    validate_order(krylov_step, 1, "krylov_step", "Krylov");

    // check inputs
    Validation checks;
    if (checks.on()) {
        check_krylov(*this);
    }
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
