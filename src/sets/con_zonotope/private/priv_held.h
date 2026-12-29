// priv_held - sets that are proved to be held by a constrained zonotope
//
// See also: priv_held.cpp

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_zonotope/private/priv.h"

#include <cstddef>
#include <optional>
#include <vector>

namespace cora::sets {

/// A set that another one is to hold: the stored one, or the intersection of the members of a
/// bundle, moved by the shift (none: not moved).
struct HeldSet {
    HostConZonotope set;
    std::vector<Zonotope> members = {};
    std::vector<double> shift = {};
};

/// The map beta + gamma x from the factors x of the held set to those of the set that holds it, and
/// the weights of the constraints of the held set that prove it.
struct HeldMap {
    /// The map, a row of gamma per factor of the held set.
    std::vector<double> beta;
    std::vector<std::vector<double>> gamma;
    /// The weights: a row per coordinate (M), per constraint of the other set (N), and per factor
    /// of it for the upper and the lower bound (P, Q).
    std::vector<std::vector<double>> M, N, P, Q;
    /// The largest absolute value of each factor.
    std::vector<double> sizes;
    /// The share by which the first generators of the held set are shortened.
    double cut = 0;
};

/// The map of the least sizes above one, each times the length of its generator, by a linear
/// program; none if the solver finds none. With `scaled`, the map of at most the size one that cuts
/// the first `scaled` generators of S the least.
std::optional<HeldMap> priv_held_map(const HeldSet &S, const HostConZonotope &T,
                                     std::size_t scaled = 0);

/// The map moved into the unit box: the factors of a size above one shortened to one, or, if T has
/// constraints, a small share of factors from the middle of T mixed in.
HeldMap priv_held_in_box(HeldMap map, const HostConZonotope &T);

/// How far a point may lie from the set that holds it: kPointsProved, times the size of the set if
/// it is larger than one.
double priv_held_reach(const HostConZonotope &T);

/// Whether the map proves, in exact arithmetic, that every point of S has one of T at most reach
/// away in every coordinate.
bool priv_held_proved(const HeldSet &S, const HostConZonotope &T, double reach, const HeldMap &map);

/// While the programs are checked (linprog_checked), Z with each generator enlarged as far as the
/// maps need it, proved to hold every set; Error::solver_issue if that fails. Else Z itself.
Zonotope priv_proved_to_hold(const Zonotope &Z, const std::vector<HeldSet> &sets);

/// The same for every member of a bundle, so that the bundle holds every set.
ZonoBundle priv_proved_to_hold(const ZonoBundle &B, const std::vector<HeldSet> &sets);

/// The map that takes the factors of the block `block` of `count` as the factors of T: S is the
/// agreement (priv_agreement) of `count` translates of T one after the other, without compaction.
HeldMap priv_selection_map(const HostConZonotope &T, std::size_t block, std::size_t count);

/// The identity, for a set T that has the generators of S and the first `rows` of its constraints.
HeldMap priv_identity_map(const HostConZonotope &S, std::size_t rows);

/// Whether T is proved to hold S, by the map of the least sizes and priv_held_reach.
bool priv_holds(const HostConZonotope &T, const HeldSet &S);

/// While the programs are checked, D with its generators shortened as far as the map needs it, so
/// that D + S is proved to lie in Z; Error::solver_issue if that fails. Else D itself.
Zonotope priv_proved_difference(const Zonotope &D, const Zonotope &S, const Zonotope &Z);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
