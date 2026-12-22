// standard - the "standard" algorithm of LinearSys::reach, step by step
//
// Each step carries the initial set by e^{A dt}; the set over the step is made from the sets at its
// ends, enlarged by the curvature of the solution inside the step and the remainder of the series
// of e^{A dt}, so that it encloses the states over the whole step [1]. Choose it first: it is the
// default and works for any linear system of moderate dimension.
//
// For one system and one zonotope in double precision on the CPU the sets include every rounding
// error, in a box (the last n generators), and nothing wraps. The box stays small if every
// eigenvalue of A is stable; with a clock, an integrator or an undamped oscillation it may grow
// exponentially: over a long horizon choose FromStart. Otherwise (a batch, a PolyZonotope, a hybrid
// location, a gradient, single precision, a GPU) each step maps the set before it, without the
// rounding errors, and the wrapping effect accumulates. Error::reach_set_explosion refuses a step
// that is too large, and a set that is not finite (also where a state decays to a subnormal).
//
// Syntax:
//           sys.reach(problem, alg::Standard{.time_step = 0.01, .taylor_terms = 4});
//           alg::Standard::Steps steps = alg::Standard{.time_step = 0.01}.start(sys, problem);
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the order of the Taylor series of the curvature enlargement, where the
//             rounding errors are not included (else the series is as long as it needs); >= 1;
//             default: 10
//           zonotope_order - with an input set, the order that the input's solution (without the
//             rounding errors: every set) is reduced to per step; >= 1; default: 50
//           linear_step - coralean: the steps of the verified float implementation (one system,
//             one initial set); else those described above; default: closed_form
//
// See also: linear_sys.h, wrapping_free.h, from_start.h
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
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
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
    int taylor_terms = 10;   ///< the order of the Taylor series, where rounding is not included
    int zonotope_order = 50; ///< with an input set, the order its solution is reduced to per step
    LinearStep linear_step = LinearStep::closed_form; ///< coralean: the verified float steps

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
            field("linear_step", &Standard::linear_step));
    }


    /// The steps of the algorithm on `sys` from the initial set (and the input set) of `problem`.
    /// The steps refer to `sys` and `problem`, which must outlive them.
    Steps<> start(const LinearSys &sys, const ReachProblem<> &problem) const;

    /// The same steps from a polynomial zonotope, which stays one (linear_step closed_form only).
    Steps<sets::PolyZonotope> start(const LinearSys &sys,
                                    const ReachProblem<sets::PolyZonotope> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
