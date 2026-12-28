// region - the set an invariant or a guard of a hybrid automaton is
//
// CORA lets the invariant and the guard of a location be a polytope, a level set or (guards) an
// interval or fullspace. A Region is a polytope (an interval is held as the polytope of its sides)
// or a level set. Every code path that worked on the polytope still does, unchanged; an operation
// that is not ported for level sets refuses them with Error::not_supported, naming itself.
//
// Syntax:
//           Region r = polytope;
//           Region r = LevelSet(f, n, CompOp::eq);
//           const Polytope &P = region_polytope(r);
//
// See also: cora/dynamics/hybrid_automaton/location/location.h, transition.h

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's invariant and guard are any contSet; here the classes a location handles

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"

#include <cstdint>
#include <string>
#include <variant>

namespace cora::dynamics {

/// The set that an invariant or a guard is: a polytope or a level set.
using Region = std::variant<sets::Polytope, sets::LevelSet>;

/// The dimension of the region.
inline int64_t region_dim(const Region &r) {
    return std::visit([](const auto &s) { return s.dim(); }, r);
}

/// The polytope of a region; a level set is refused with Error::not_supported naming `what`.
inline const sets::Polytope &region_polytope(const Region &r) {
    if (const auto *P = std::get_if<sets::Polytope>(&r)) {
        return *P;
    }
    CORA_FAIL(Error::not_supported,
              std::string("a level set invariant or guard is not supported here"));
}

/// The level set of a region, or null for a polytope.
inline const sets::LevelSet *region_level_set(const Region &r) {
    return std::get_if<sets::LevelSet>(&r);
}

/// Whether two regions are of one kind and equal up to tol: polytopes as sets, level sets by
/// their constraints.
bool region_isequal(const Region &a, const Region &b, double tol);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
