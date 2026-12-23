// standard - the "standard" algorithm of LinearSys::reach, step by step
//
// The sets of every step enclose the states over the whole step: the sets at its ends, enlarged by
// the curvature of the solution and the remainder of the series of e^{A dt} [1]. It is the default
// and works for any linear system of moderate dimension; over many steps the wrapping effect
// accumulates, FromStart avoids that.
//
// The option method chooses the steps, the default by the backend of the data. On the lean backend
// they are the sound ones, which are proven: every rounding error is in the sets (their last n
// generators are its box). On all others the sets are without the rounding errors, not proven.
// The sound sets are much wider over a long horizon if A is not stable (undamped, an integrator, a
// clock): linear_step = coralean has no such limit. A set that is not finite is
// Error::reach_set_explosion: take a smaller time_step where ||A|| dt is large (coralean: at most
// 1), a smaller t_final where the state overflows.
//
// Syntax:
//           sys.reach(problem, alg::Standard{.time_step = 0.01, .taylor_terms = 4});
//           alg::Standard::Steps steps = alg::Standard{.time_step = 0.01}.start(sys, problem);
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the order of the Taylor series of the curvature enlargement; >= 1; the
//             sound steps choose it themselves; default: 10
//           zonotope_order - with an input set, the order the sets are reduced to per step (sound:
//             the solution of the input); >= 1; default: 50
//           linear_step - coralean: the steps of the verified float implementation (one system,
//             one initial set; method stays automatic); else those of method; default: closed_form
//           method - automatic ("auto" in Python): sound on the lean backend, cora elsewhere;
//             sound: on any backend, for one system and one zonotope in double precision on the
//             CPU without a gradient, else an error; cora: the steps with the matrix exponential,
//             which the lean backend does not have; default: automatic
//           curvature - the sound steps only: speed bounds the curvature of a step from A x + u,
//             tighter near an equilibrium; matrix by the state and the input one by one; automatic
//             ("auto" in Python): speed with a constant input, else matrix; default: automatic
//
// See also: linear_sys.h, standard_method.h, curvature.h, wrapping_free.h, from_start.h
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_reach_standard.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/set_operations.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/linear_sys/algorithms/standard_method.h"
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
    LinearStep linear_step = LinearStep::closed_form;  ///< coralean: the verified float steps
    StandardMethod method = StandardMethod::automatic; ///< which steps: automatic, sound or cora
    Curvature curvature = Curvature::automatic;        ///< the sound steps: from A x + u or not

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
            field("linear_step", &Standard::linear_step), field("method", &Standard::method),
            field("curvature", &Standard::curvature));
    }


    /// The steps of the algorithm on `sys` from the initial set (and the input set) of `problem`.
    /// The steps refer to `sys` and `problem`, which must outlive them.
    Steps<> start(const LinearSys &sys, const ReachProblem<> &problem) const;

    /// The same steps from a polynomial zonotope, which stays one (method cora only).
    Steps<sets::PolyZonotope> start(const LinearSys &sys,
                                    const ReachProblem<sets::PolyZonotope> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
