// krylov - the "krylov" algorithm of LinearSys::reach, in Krylov subspaces
//
// The center and each generator of the initial set and each column of B are propagated in their
// own Krylov subspace, restarted in windows; a window ends where the error bound of the subspace
// would exceed krylov_error [1, 2]. LinearSys.reachKrylovSoundFloat of CORALean, proven an
// enclosure with outward rounding (here every step of it, rounded to nearest): the error bounds
// and the curvature enter the sets. The sets are the output's (y = C x), and A is only multiplied,
// so it may be sparse. Choose it for systems of very high dimension, where e^{A dt} cannot be
// formed. A step whose sets are not finite is Error::reach_set_explosion; CORALean returns them.
//
// Syntax:
//           sys.reach(problem, alg::Krylov{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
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
//    [2] T. Jawecki, W. Auzinger, O. Koch. "Computable upper error bounds for Krylov
//        approximations to matrix exponentials and associated phi-functions", BIT Numerical
//        Mathematics, 2020.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_reach_krylov.m
// CORALean: ContDynamics/LinearSys/Operations/ReachKrylovSoundFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"
#include "cora/global/tensor/tolerance.h"

#include <tuple>

namespace cora::dynamics {
class LinearSys;
}

namespace cora::dynamics::alg {
/// The linear algorithm "krylov": every vector of the initial set and every column of B in its own
/// Krylov subspace, restarted in windows where the error bound would exceed krylov_error; every
/// step of reachKrylovSoundFloat of CORALean, rounded to nearest. The sets are the output's.
struct Krylov {
    double time_step = 0;                         ///< the step size, required
    int zonotope_order = 50;                      ///< the order the sets are reduced to per step
    double krylov_error = numerics::kKrylovError; ///< the tolerance of the error bound per window
    int krylov_step = 20; ///< how much the order of a subspace grows per try

    /// The name of the algorithm, "krylov".
    static constexpr const char *name = "krylov";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "Krylov";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::Krylov";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &Krylov::time_step, options::time_step),
            field("zonotope_order", &Krylov::zonotope_order, options::zonotope_order),
            field("krylov_error", &Krylov::krylov_error, options::krylov_error),
            field("krylov_step", &Krylov::krylov_step, options::krylov_step));
    }


    /// Raises if `problem` is not a single system and initial set.
    void check(const LinearSys &sys, const ReachProblem<> &problem) const;

    /// The steps of the algorithm, as sets of the output, on `sys` (a single system and initial
    /// set). The steps refer to `sys` and `problem`, which must outlive them.
    Steps<> start(const LinearSys &sys, const ReachProblem<> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
