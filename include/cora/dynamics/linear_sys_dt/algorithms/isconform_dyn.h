// isconform_dyn - the "dyn" algorithm of LinearSysDT::isconform: the output sets in closed form
//
// The check of isconform without options: the deviations of the measurements from the nominal
// outputs must lie in the zonotopes of the general output matrices (see isconform.cpp). Choose it
// for a linear discrete-time system: it is exact and fast, and decides every horizon.
//
// Syntax:
//           sys.isconform(test_suite, problem, alg::IsconformDyn{});
//
// See also: isconform_brute_force.h, linear_sys_dt.h
//
// References: none (the closed form is that of isconform.cpp)

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/isconform_dyn.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <tuple>

namespace cora::dynamics::alg {
/// The conformance check by the closed-form output sets.
struct IsconformDyn {
    /// The name of the algorithm, "dyn".
    static constexpr const char *name = "dyn";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "IsconformDyn";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::IsconformDyn";

    /// The fields of the options: none.
    static constexpr auto fields() { return std::make_tuple(); }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
