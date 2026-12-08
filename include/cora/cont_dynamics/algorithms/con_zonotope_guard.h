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

#include "cora/cont_dynamics/algorithms/checks.h"
#include "cora/cont_dynamics/algorithms/cut_box.h"
#include "cora/cont_dynamics/algorithms/enclose.h"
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

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("enclose", &ConZonotopeGuard::enclose),
                               field("guard_order", &ConZonotopeGuard::guard_order),
                               field("box", &ConZonotopeGuard::box),
                               field("fm_passes", &ConZonotopeGuard::fm_passes));
    }

    /// Refuses invalid values of the options.
    void validate() const {
        validate_enclose(enclose, "ConZonotopeGuard");
        validate_order(guard_order, 1, "guard_order", "ConZonotopeGuard");
        validate_order(fm_passes, 0, "fm_passes", "ConZonotopeGuard");
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
