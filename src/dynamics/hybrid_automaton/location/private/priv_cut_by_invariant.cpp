// priv_cut_by_invariant - the sets of a location cut by its invariant
//
// A run leaves the location when it leaves the invariant, so that the part of a set beyond it holds
// no state of the location. A set that is not certainly inside becomes its exact intersection with
// the invariant, a constrained zonotope; a polynomial zonotope is enclosed by its zonotope first.
// The last set over a step is dropped with its end if it misses the invariant.
//
// Syntax:
//           priv_cut_by_invariant(loc, R);
//           Zonotope S = priv_onto_guard(Z, guard);
//           bool maps = priv_maps_start(method);
//
// Inputs:
//           loc - the location, whose invariant is a polytope
//           R - the reachable sets of the location
//           Z - a zonotope
//           guard - a hyperplane
//           method - a guard intersection
//
// Outputs:
//           R - the sets, cut in place
//           S - the zonotope projected orthogonally onto the hyperplane
//           maps - whether the method maps the set before the crossing
//
// See also: priv_location_reach, priv_guard_intersect

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@location/potOut.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hyperplane_map.h"
#include "cora/dynamics/hybrid_automaton/algorithms/pancake.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"

#include <optional>
#include <string>
#include <variant>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The invariant, which must be a polytope.
const Polytope &aux_invariant(const Location &loc) {
    const auto *inv = std::get_if<Polytope>(&loc.invariant());
    if (inv == nullptr) {
        CORA_FAIL(Error::not_supported,
                  std::string("intersect_invariant needs an invariant that is a polytope"));
    }
    return *inv;
}

/// The set cut by the invariant, itself if it lies inside; none if the two do not meet.
std::optional<Set> aux_cut(const Set &S, const Polytope &inv) {
    if (inv.contains(*S)) {
        return S;
    }
    const std::vector<Zonotope> parts = priv_zonotopes(S);
    const ConZonotope whole =
        parts.size() == 1 ? ConZonotope(parts.front()) : ZonoBundle(parts).con_zonotope();
    const ConZonotope cut = whole.intersect(inv);
    return cut.representsa("emptySet") ? std::nullopt : std::optional<Set>(cut);
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_maps_start(const alg::GuardIntersect &method) {
    // 1. the two methods without an intersection
    return std::holds_alternative<alg::HyperplaneMap>(method) ||
           std::holds_alternative<alg::Pancake>(method);
}

Zonotope priv_onto_guard(const Zonotope &Z, const Polytope &guard) {
    // 1. the unit normal and the offset
    const auto [a, d] = priv_hyperplane(guard);
    // 2. x - a (a'x - d)
    const Tensor M = Z.center().eye_like(Z.dim()) - a.matmul(a.matrix_transpose());
    return Z.linear_map(M) + (a * d).squeeze(-1);
}

void priv_cut_by_invariant(const Location &loc, ReachSet<Set> &R) {
    // 1. the invariant as a polytope
    const Polytope &inv = aux_invariant(loc);
    // 2. a last set beyond it goes, with the set at its end
    if (!R.time_interval.empty() && !aux_cut(R.time_interval.back(), inv)) {
        R.time_interval.pop_back();
        R.time_interval_times.pop_back();
        R.time_point.pop_back();
        R.time_point_times.pop_back();
    }
    // 3. the sets over the steps
    for (Set &S : R.time_interval) {
        S = aux_cut(S, inv).value_or(S);
    }
    // 4. the sets at the time points; one beyond the invariant stays as it is
    for (Set &S : R.time_point) {
        S = aux_cut(S, inv).value_or(S);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
