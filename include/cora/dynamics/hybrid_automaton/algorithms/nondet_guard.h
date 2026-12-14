// nondet_guard - the guard intersection "nondet_guard" of HybridAutomaton::reach
//
// The sets are enclosed by one box per basis first, then intersected with the guard as constrained
// zonotopes [1]. Choose it for large uncertain guards, where a jump may or may not happen.
//
// Syntax:
//           alg::HybridStandard{.guard_intersect = alg::NondetGuard{.box = alg::CutBox::both}}
//
// Options:
//           enclose - the bases of the enclosure; at least one; default: box
//           box - how a cut is boxed; default: fm
//           fm_passes - the Fourier-Motzkin passes of box fm and both; >= 0; default: 10
//
// See also: hybrid_automaton.h, zono_girard.h
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Avoiding geometric intersection operations in reachability
//        analysis of hybrid systems", HSCC 2012.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: hybridDynamics/@location/guardIntersect.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/hybrid_automaton/algorithms/cut_box.h"
#include "cora/dynamics/hybrid_automaton/algorithms/enclose.h"
#include "cora/global/options.h"

#include <tuple>
#include <vector>

namespace cora::dynamics::alg {
/// The guard intersection "nondetGuard": the sets are enclosed by one box per basis first, then
/// intersected with the guard as constrained zonotopes; for large uncertain guards.
struct NondetGuard {
    std::vector<Enclose> enclose{Enclose::box}; ///< the bases of the enclosure
    CutBox box = CutBox::fm;                    ///< how a cut is boxed
    int fm_passes = 10;                         ///< the Fourier-Motzkin passes of box fm and both

    /// The name of the algorithm, "nondet_guard".
    static constexpr const char *name = "nondet_guard";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "NondetGuard";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::NondetGuard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("enclose", &NondetGuard::enclose, options::enclose),
                               field("box", &NondetGuard::box),
                               field("fm_passes", &NondetGuard::fm_passes, options::fm_passes));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
