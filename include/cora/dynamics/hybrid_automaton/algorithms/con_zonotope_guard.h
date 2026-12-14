// con_zonotope_guard - the guard intersection "con_zonotope" of HybridAutomaton::reach
//
// Each set, reduced to guard_order, is intersected with the guard as a constrained zonotope, and
// the union is enclosed per basis. Choose it for guards that are polytopes or other constrained
// zonotopes, and when the enclosure of ZonoGirard is too loose.
//
// Syntax:
//           alg::HybridStandard{.guard_intersect = alg::ConZonotopeGuard{.guard_order = 5}}
//
// Options:
//           enclose - the bases of the enclosure; at least one; default: box
//           guard_order - the order the sets are reduced to first, required; >= 1; default: 0
//           box - how a cut is boxed; default: fm
//           fm_passes - the Fourier-Motzkin passes of box fm and both; >= 0; default: 10
//
// See also: hybrid_automaton.h, nondet_guard.h
//
// References: none (CORA's guardIntersect lists its papers for the whole operation, not per method)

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
/// The guard intersection "conZonotope": each set, reduced to guard_order, is intersected with the
/// guard as a constrained zonotope, and the union is enclosed per basis.
struct ConZonotopeGuard {
    std::vector<Enclose> enclose{Enclose::box}; ///< the bases of the enclosure
    int guard_order = 0;     ///< the order the sets are reduced to first, required
    CutBox box = CutBox::fm; ///< how a cut is boxed
    int fm_passes = 10;      ///< the Fourier-Motzkin passes of box fm and both

    /// The name of the algorithm, "con_zonotope".
    static constexpr const char *name = "con_zonotope";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "ConZonotopeGuard";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::ConZonotopeGuard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("enclose", &ConZonotopeGuard::enclose, options::enclose),
            field("guard_order", &ConZonotopeGuard::guard_order, options::at_least(1)),
            field("box", &ConZonotopeGuard::box),
            field("fm_passes", &ConZonotopeGuard::fm_passes, options::fm_passes));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
