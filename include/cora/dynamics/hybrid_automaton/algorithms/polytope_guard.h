// polytope_guard - the guard intersection "polytope" of HybridAutomaton::reach
//
// Each set is cut by the guard as it is, without a reduction, and the union of the cuts is enclosed
// per basis: ConZonotopeGuard without its guard_order. Choose it for tight sets at guards that are
// polytopes, with the box cert for exact cuts; its linear programs grow with the generators.
//
// Syntax:
//           alg::HybridStandard{.guard_intersect = alg::PolytopeGuard{.fm_passes = 5}}
//
// Options:
//           enclose - the bases of the enclosure; at least one; default: box
//           box - how a cut is boxed; default: fm
//           fm_passes - the Fourier-Motzkin passes of box fm and both; >= 0; default: 10
//
// See also: hybrid_automaton.h, guard_intersect.h
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Computing reachable sets of hybrid systems using a
//        combination of zonotopes and polytopes", Nonlinear Analysis: Hybrid Systems, 2010.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@location/guardIntersect_polytope.m
// CORALean: HybridDynamics/Operations/GuardIntersectPolytopeHFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/hybrid_automaton/algorithms/con_zonotope_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/cut_box.h"
#include "cora/dynamics/hybrid_automaton/algorithms/enclose.h"
#include "cora/global/options.h"

#include <tuple>
#include <vector>

namespace cora::dynamics::alg {

/// The guard intersection "polytope": each set cut by the guard without a reduction.
struct PolytopeGuard {
    std::vector<Enclose> enclose{Enclose::box}; ///< the bases of the enclosure
    CutBox box = CutBox::fm;                    ///< how a cut is boxed
    int fm_passes = 10;                         ///< the Fourier-Motzkin passes of box fm and both

    /// The name of the algorithm, "polytope".
    static constexpr const char *name = "polytope";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "PolytopeGuard";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::PolytopeGuard";

    /// The same cut as the method con_zonotope at an order that no set reaches.
    ConZonotopeGuard cut() const { return {enclose, 1 << 20, box, fm_passes}; }

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("enclose", &PolytopeGuard::enclose, options::enclose),
                               field("box", &PolytopeGuard::box),
                               field("fm_passes", &PolytopeGuard::fm_passes, options::fm_passes));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
