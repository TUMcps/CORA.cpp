// pot_out - the reachable sets of a location cut to its invariant
//
// The sets whose index lies in one of the ranges (those next to a guard) are intersected with the
// invariant; the last set of all is dropped if nothing of it lies in the invariant. The caller cuts
// its times to the number of sets returned.
//
// Syntax:
//           std::vector<sets::Set> cut = loc.pot_out(R, ranges);
//
// Inputs:
//           loc - a location
//           R - the reachable sets, in time order
//           ranges - pairs [first, last] of indices into R (0-based, both included)
//
// Outputs:
//           cut - the sets, those in the ranges intersected with the invariant
//
// Guarantee: outer
//
// See also: Location, sets::intersect

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       27-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@location/potOut.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises unless every range lies within the sets.
void aux_check_inputs(std::size_t sets, const std::vector<std::array<int64_t, 2>> &ranges) {
    for (const std::array<int64_t, 2> &r : ranges) {
        if (!(0 <= r[0] && r[0] <= r[1] && r[1] < int64_t(sets))) {
            CORA_FAIL(Error::wrong_value, "a range [first, last] must lie in 0, ..., " +
                                              std::to_string(int64_t(sets) - 1));
        }
    }
}

/// Whether the index k lies in one of the ranges.
bool aux_in(const std::vector<std::array<int64_t, 2>> &ranges, int64_t k) {
    for (const std::array<int64_t, 2> &r : ranges) {
        if (r[0] <= k && k <= r[1]) {
            return true;
        }
    }
    return false;
}

/// The set as a polytope, cut by the invariant.
sets::Set aux_cut(const Region &invariant, const sets::Set &S) {
    const std::optional<sets::Set> P = S->representsa_as("polytope");
    if (!P) {
        CORA_FAIL(Error::not_supported, "no polytope of a " + S.class_name());
    }
    return std::visit([&](const auto &inv) { return sets::intersect(inv, **P); }, invariant);
}

/// Whether nothing of the set S lies in the invariant; S may be cut already. A set without a
/// polytope is not tested and stays.
bool aux_left(const Region &invariant, const sets::Set &S, bool cut) {
    if (cut) {
        return S->representsa("emptySet");
    }
    return S->representsa_as("polytope") && aux_cut(invariant, S)->representsa("emptySet");
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<sets::Set> Location::pot_out(std::vector<sets::Set> R,
                                         const std::vector<std::array<int64_t, 2>> &ranges) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(R.size(), ranges);
    }

    // 1. the sets in the ranges, as polytopes, cut by the invariant
    for (std::size_t k = 0; k < R.size(); ++k) {
        if (aux_in(ranges, int64_t(k))) {
            R[k] = aux_cut(invariant(), R[k]);
        }
    }
    // 2. without the last set if it has left the invariant, in a range or not
    if (!R.empty() && aux_left(invariant(), R.back(), aux_in(ranges, int64_t(R.size()) - 1))) {
        R.pop_back();
    }
    // 3. the sets that are left
    return R;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
