// standard - the "standard" algorithm of LinearSys::reach, step by step
//
// The sets of every step enclose the states over the whole step: the sets at its ends, enlarged by
// the curvature of the solution and the remainder of the series of e^{A dt} [1]. It is the default
// and works for any linear system of moderate dimension; over many steps the wrapping effect
// accumulates, FromStart avoids that.
//
// For zonotopes the steps are proven: the formulas of a CORALean theorem compute the sets (their
// last n generators are the box of the errors), for one system and one set and for batches of
// systems, initial sets and input sets, in float64 and float32, on the CPU and CUDA GPUs, with a
// gradient. The rounding errors of this run at nearest are not covered. For a polynomial zonotope
// every step maps the sets of the step before by e^{A dt}, with the curvature of the constant input
// mapped from step to step: no proof, a warning (Warning::unsound), `proven` is false. A set that
// is not finite is Error::reach_set_explosion, which names the member of a batch: take a smaller
// time_step where ||A|| dt is large, a smaller t_final where the state overflows.
//
// Syntax:
//           sys.reach(problem, alg::Standard{.time_step = 0.01, .taylor_terms = 4});
//           alg::Standard::Steps steps = alg::Standard{.time_step = 0.01}.start(sys, problem);
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the order of the Taylor series of the curvature enlargement; >= 1; only
//             for a polynomial zonotope and coralean, the proven steps choose it; default: 10
//           zonotope_order - with an input set, the order the sets are reduced to per step (proven
//             steps: the solution of the input); >= 1; default: 50
//           curvature - the proven steps only: speed bounds the curvature of a step from A x + u,
//             tighter near an equilibrium; matrix by the state and the input one by one; automatic
//             ("auto" in Python): speed with a constant input, else matrix; default: automatic
//
// See also: linear_sys.h, curvature.h, wrapping_free.h, from_start.h
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's steps are those of priv_reach_standard, without the rounding errors
// CORA.cpp: coracpp/linearSys/reach_standard_sound

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/set_operations.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/global/options.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <tuple>

namespace cora::dynamics {
class LinearSys;
}

namespace cora::dynamics::alg {
/// The operations the steps of Standard apply to the set: the maps by e^{A dt}
/// and by the interval matrix of the curvature, the enclosure of a step, the sums with the
/// curvature, the input solutions and the constant input, and the reduction.
using StandardOperations =
    SetOperations<ops::HasLinearMap, ops::HasIntervalMatrixMap, ops::HasEnclose, ops::HasPlusSame,
                  ops::HasPlusZonotope, ops::HasReduce>;

/// The linear algorithm "standard": the sets of every step are enclosed and propagated.
struct Standard {
    double time_step = 0;    ///< the step size, required
    int taylor_terms = 10;   ///< the order of the Taylor series of the curvature enlargement
    int zonotope_order = 50; ///< with an input set, the order of the sets after each step
    Curvature curvature = Curvature::automatic; ///< the proven steps: from A x + u or not

    /// The name of the algorithm, "standard".
    static constexpr const char *name = "standard";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "Standard";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::Standard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &Standard::time_step, options::time_step),
            field("taylor_terms", &Standard::taylor_terms, options::taylor_terms),
            field("zonotope_order", &Standard::zonotope_order, options::zonotope_order),
            field("curvature", &Standard::curvature));
    }


    /// The steps of the algorithm on `sys` from the initial set (and the input set) of `problem`.
    /// The steps refer to `sys` and `problem`, which must outlive them.
    Steps<> start(const LinearSys &sys, const ReachProblem<> &problem) const;

    /// The same steps from a polynomial zonotope, which stays one (not proven).
    Steps<sets::PolyZonotope> start(const LinearSys &sys,
                                    const ReachProblem<sets::PolyZonotope> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
