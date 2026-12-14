// zono_girard - the guard intersection "zono_girard" of HybridAutomaton::reach
//
// The intersection of each set with the hyperplane of the guard, bounded per axis of the basis by
// Girard's 2-D zonogon search [1]. Choose it for guards that are hyperplanes or halfspaces: it is
// the default and cheap.
//
// Syntax:
//           alg::HybridStandard{.guard_intersect = alg::ZonoGirard{.enclose = {alg::Enclose::pca}}}
//
// Options:
//           enclose - the bases of the enclosure; at least one; default: box
//
// See also: hybrid_automaton.h, nondet_guard.h
//
// References:
//    [1] A. Girard, C. Le Guernic. "Zonotope/hyperplane intersection for hybrid systems
//        reachability analysis", HSCC 2008.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: hybridDynamics/@location/guardIntersect.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/hybrid_automaton/algorithms/enclose.h"
#include "cora/global/options.h"

#include <tuple>
#include <vector>

namespace cora::dynamics::alg {
/// The guard intersection "zonoGirard": the intersection of each set with the hyperplane of the
/// guard, bounded per axis of the basis by Girard's 2-D zonogon search.
struct ZonoGirard {
    std::vector<Enclose> enclose{Enclose::box}; ///< the bases of the enclosure

    /// The name of the algorithm, "zono_girard".
    static constexpr const char *name = "zono_girard";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "ZonoGirard";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::ZonoGirard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("enclose", &ZonoGirard::enclose, options::enclose));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
