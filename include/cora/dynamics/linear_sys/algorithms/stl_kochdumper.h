// stl_kochdumper - verification of a linear system against signal temporal logic
//
// For logic specifications (Specification::logic): reachable sets that keep one factor per
// initial generator and per input step, the formula and its negation in sampled time, and the
// factors for which a predicate may be violated [1]. The step is halved until the formula is shown
// or a falsifying input is found.
//
// Syntax:
//           sys.verify(problem, {Specification::logic(phi)}, alg::StlKochdumper{});
//           sys.verify(problem, specs, alg::StlKochdumper{.max_steps = 4096});
//
// See also: linear_sys.h, stl.h
//
// References:
//    [1] N. Kochdumper et al. "Fully-Automated Verification of Linear Time-Invariant Systems
//        against Signal Temporal Logic Specifications via Reachability Analysis".

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/private/priv_verifySTL_kochdumper.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {
/// The verification algorithm "stl:kochdumper" of signal temporal logic: refines the time step
/// until reachable sets show the formula or a falsifying initial state and input are found.
struct StlKochdumper {
    int max_steps = 1024; ///< the most steps of a pass; beyond it no verdict

    /// The name of the algorithm, "stl_kochdumper".
    static constexpr const char *name = "stl_kochdumper";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "StlKochdumper";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::StlKochdumper";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        // the options of the Python keywords
        return std::make_tuple(
            field("max_steps", &StlKochdumper::max_steps,
                  options::max_iterations.but(
                      {.doc = "the most steps of a pass; beyond it no verdict"})));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
