// own_guard - a guard intersection of one's own for HybridStandard
//
// Names a method that a program added to the table of the guard intersections.
//
// Syntax:
//           methods::hybrid_automaton_reach_guard_intersect().add("my_cut", f);
//           alg::HybridStandard alg{.time_step = {0.01}, .guard_intersect =
//           alg::OwnGuard{"my_cut"}};
//
// Options:
//           method - the name of the own method, required
//
// See also: cora/dynamics/hybrid_automaton/methods.h, guard_intersect.h
//
// References: none (the method is the user's)

// Authors:       Claude Opus 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses the guard intersection among fixed strings.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/options.h"

#include <string>
#include <tuple>

namespace cora::dynamics::alg {
/// A guard intersection of one's own: the method of the name in the table of the guard
/// intersections. A run with it is not proven, and its result names the method in `trusted`.
struct OwnGuard {
    std::string method; ///< the name of the own method

    /// The name of the algorithm, "own_guard".
    static constexpr const char *name = "own_guard";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "OwnGuard";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::OwnGuard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() { return std::make_tuple(field("method", &OwnGuard::method)); }

    /// Raises Error::wrong_value if the table has no own method of the name.
    void validate_across() const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
