// inner - the algorithm "inner" of LinearSys::reach, an inner approximation of the reachable set
//
// The sets at the step times lie inside the set that the system reaches at these times: each step
// maps the set by e^{A dt} and adds the constant-input solution T B (U + u) with T the integral of
// e^{A s} over a step; inputs held constant over a step are among all inputs, so the sums are
// reachable. After each step the set is reduced from inside to zonotope_order. The result has
// time points only: nothing is claimed between the steps. Choose it to show that states are
// reachable, as the counterpart of the enclosures of the other algorithms.
//
// Syntax:
//           sys.reach(problem, alg::Inner{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           zonotope_order - the order the sets are reduced to from inside; >= 1; default: 50
//           reduction_technique - how generators are combined: "sum" (the shortest become one),
//             "yang", "raghuraman"; default: "sum"
//
// See also: linear_sys.h, standard.h, nonlinear_inner.h
//
// References: none (CORA's reachInner of linear systems cites no paper)

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/reachInner.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"

#include <string>
#include <tuple>

namespace cora::dynamics {
class LinearSys;
}

namespace cora::dynamics::alg {
/// The linear algorithm "inner": the sets at the step times are inside the reachable set, each
/// step mapped by e^{A dt}, added to the constant-input solution and reduced from inside.
struct Inner {
    double time_step = 0;                    ///< the step size, required
    int zonotope_order = 50;                 ///< the order the sets are reduced to from inside
    std::string reduction_technique = "sum"; ///< how generators are combined by the reduction

    /// The name of the algorithm, "inner".
    static constexpr const char *name = "inner";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "Inner";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::Inner";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &Inner::time_step, options::time_step),
            field("zonotope_order", &Inner::zonotope_order, options::zonotope_order),
            field("reduction_technique", &Inner::reduction_technique,
                  options::one_of({{"sum", "the shortest generators become one"},
                                   {"yang", "the closest pair becomes its sum or difference"},
                                   {"raghuraman", "each short generator joins the big one it "
                                                  "is most aligned with"}})));
    }

    /// Raises if the horizon is below one step or the input does not fit the steps.
    void check(const LinearSys &sys, const ReachProblem<> &problem) const;

    /// The inner approximation of the reachable set at the step times (time_point only).
    ReachSet<> run(const LinearSys &sys, const ReachProblem<> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
