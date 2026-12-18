// isconform_brute_force - the "brute_force" algorithm of LinearSysDT::isconform
//
// The check by reachability: for each test case, the reachable outputs from its initial state
// plus R0 under its inputs plus U, W and V (reach, then output_set), each reduced to
// post_processing_order * p generators if that is set, must contain every measurement of the test
// case at its time. Choose it to cross-check the closed form of "dyn" or for a reduced check.
//
// Syntax:
//           sys.isconform(test_suite, problem, alg::IsconformBruteForce{});
//           sys.isconform(test_suite, problem, alg::IsconformBruteForce{.zonotope_order = 20});
//
// Options:
//           zonotope_order - the order the reachable sets are reduced to per step; >= 1;
//             default: 50
//           post_processing_order - the order the output sets are reduced to before the check;
//             0: none; >= 0; default: 0
//
// See also: isconform_dyn.h, linear_sys_dt.h, discrete_standard.h
//
// References: none (reachability and containment, as isconform states them)

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/private/priv_isconform_BF.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {
/// The conformance check by the reachable output sets of every test case.
struct IsconformBruteForce {
    int zonotope_order = 50;       ///< the order the reachable sets are reduced to per step
    int post_processing_order = 0; ///< the order of the output sets in the check; 0: unreduced

    /// The name of the algorithm, "brute_force".
    static constexpr const char *name = "brute_force";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "IsconformBruteForce";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::IsconformBruteForce";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("zonotope_order", &IsconformBruteForce::zonotope_order, options::zonotope_order),
            field("post_processing_order", &IsconformBruteForce::post_processing_order,
                  options::at_least(0).but(
                      {.doc = "the order the output sets are reduced to before the check; 0: none",
                       .example = "1"})));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
