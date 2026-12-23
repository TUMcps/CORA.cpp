// priv_float_con_zonotope - a zonotope cut by rows on its factors, for the proven guard cuts
//
// A constrained zonotope on the host: <c, G> plus an error box,
// over the factors x in [-1, 1]^h with A x <= b + |slack| and Ae x = be. The operations are
// a proven definition at nearest rounding, bit for bit; every rounding goes outward into the slacks
// or the box, so a cut always holds the states of the set in the guard.
//
// Syntax:
//           FloatConZono K = priv_float_cut(priv_float_all(bundle), guard);
//           Box I = priv_float_box(priv_float_map(M, K), box, fm_passes);
//           std::optional<FloatZono> Z = priv_float_tighten(Z0, guard);
//
// See also: priv_float_zonotope, priv_sound_cut

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the host sets of the proven guard cuts
// CORA.cpp: coracpp/hybridAutomaton/reach_sound
// CORA.cpp: coracpp/location/box_cut
// CORALean: ContSet/ConZonotope/Float/ConZonotope.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/cut_box.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"

#include <optional>
#include <vector>

namespace cora::dynamics {

/// The rows A x <= b and the equalities Ae x = be of a polytope on the host, one vector per row.
struct HostRows {
    std::vector<HostVec> A;
    HostVec b;
    std::vector<HostVec> Ae;
    HostVec be;
};

/// The set <c, G> + e over the factors in the unit box within the rows; each b may be exceeded by
/// its slack.
struct FloatConZono {
    HostVec c;
    std::vector<HostVec> G;
    HostRows P;
    HostVec slack;
    Box e;
};

/// The rows of a polytope.
HostRows priv_float_rows(const sets::Polytope &P);

/// All members of the bundle at once (ZonoBundle.conZonotopeAll): the first, intersected with each
/// of the others.
FloatConZono priv_float_all(const FloatBundle &B);

/// The set within the rows of the guard (ConZonotope.intersectHPolytope).
FloatConZono priv_float_cut(FloatConZono K, const HostRows &guard);

/// M K (ConZonotope.mtimes).
FloatConZono priv_float_map(const HostVec &M, const FloatConZono &K);

/// An interval enclosure by the method (ConZonotope.box). The multipliers of `cert` come from the
/// linear programs of CORA.cpp, and a Farkas certificate of an empty set gives an inverted box.
Box priv_float_box(const FloatConZono &K, alg::CutBox method, int fm_passes);

/// The zonotope Z cut by the rows of the guard and enclosed by a zonotope again, the ranges of its
/// factors bounded in one pass over the rows; none if a range is empty (rescaleIterFloat).
std::optional<FloatZono> priv_float_tighten(const FloatZono &Z, const HostRows &guard);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
