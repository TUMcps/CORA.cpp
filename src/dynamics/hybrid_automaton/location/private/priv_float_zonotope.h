// priv_float_zonotope - a zonotope with an error box in doubles, as the proven hybrid reach has it
//
// The sets of the proven hybrid reach are zonotopes <c, G> plus a box e that holds every rounding
// error, on the host. The operations are a proven definition at nearest rounding, bit for bit: a
// sum over an index runs from the last index down, a fold over a list from its first element, and
// the difference of the two roundings of a number x is written x - x (0, but NaN for an overflow,
// so that the box shows it). A bundle is the intersection of its members.
//
// Syntax:
//           FloatZono Y = priv_float_plus(priv_float_map(M, rows, Z), V);
//           Box I = priv_float_box(Z);
//           double h = priv_float_support(Z, a);
//           Set S = priv_float_set(bundle, like);
//
// See also: priv_float_con_zonotope, priv_sound_visit

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the host sets of the proven hybrid reach
// CORA.cpp: coracpp/hybridAutomaton/reach_sound
// CORALean: ContSet/Zonotope/Float/Operations/Basic.lean
// CORALean: ContSet/ZonoBundle/Float/Operations/BoxMeet.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace cora::dynamics {

/// A vector, or a matrix row by row.
using HostVec = std::vector<double>;

/// The zonotope <c, G> (G: one vector per generator) plus the error box [e.first, e.second].
struct FloatZono {
    HostVec c;
    std::vector<HostVec> G;
    Box e;
};

/// The intersection of its members.
using FloatBundle = std::vector<FloatZono>;


// The operations ----------------------------------------------------------------------------------

/// a'b, summed from the last index.
double priv_float_dot(const HostVec &a, const HostVec &b);

/// The vector with every sign changed.
HostVec priv_float_negated(const HostVec &a);

/// M x for the (rows, n) matrix M, row by row (mulVecDown).
HostVec priv_float_times(const HostVec &M, const HostVec &x);

/// M' for the (rows, cols) matrix M.
HostVec priv_float_transposed(const HostVec &M, std::size_t cols);

/// M Z (Zonotope.mtimes), the error box under M (Interval.mtimes).
FloatZono priv_float_map(const HostVec &M, const FloatZono &Z);

/// Y + Z (Zonotope.plus).
FloatZono priv_float_plus(const FloatZono &Y, const FloatZono &Z);

/// The point w as a zonotope.
FloatZono priv_float_point(const HostVec &w);

/// The set P Z + d c for P = I - c c' (ContSet.projectOnHyperplaneFloat).
FloatZono priv_float_project(const FloatZono &Z, const HostVec &c, double d);

/// The interval enclosure (Zonotope.interval).
Box priv_float_box(const FloatZono &Z);

/// An upper bound of a'x over the zonotope (Zonotope.boundDot).
double priv_float_support(const FloatZono &Z, const HostVec &a);

/// The least of the members' bounds of a'x (ZonoBundle.boundDot).
double priv_float_support(const FloatBundle &B, const HostVec &a);

/// The zonotope of a box: its center and a generator per axis (Interval.zonotope).
FloatZono priv_float_of_box(const Box &I);

/// At most order * n generators, by Girard's rule; the others become a box (Zonotope.reduceGirard).
FloatZono priv_float_reduce(const FloatZono &Z, int order);

/// The error box as generators where it is not zero (Zonotope.absorbRoundingIfAny).
FloatZono priv_float_absorbed(const FloatZono &Z);

/// Whether every entry is finite.
bool priv_float_finite(const FloatBundle &B);


// Boxes -------------------------------------------------------------------------------------------

/// The boxes f of the members, intersected in order (ZonoBundle.boxMeet).
Box priv_float_meet(const FloatBundle &B, const std::function<Box(const FloatZono &)> &f);

/// The interval enclosures of the members, intersected in order.
Box priv_float_bundle_box(const FloatBundle &B);

/// The box I joined with J (Interval.or).
void priv_float_join(Box &I, const Box &J);

/// Whether an upper end is below its lower end (Interval.representsa_emptySet).
bool priv_float_empty(const Box &I);


// The sets of the library -------------------------------------------------------------------------

/// The zonotope on the host, without an error.
FloatZono priv_float_from(const sets::Zonotope &Z);

/// The zonotope or the bundle on the backend of `like`, each error box as n generators.
sets::Set priv_float_set(const FloatBundle &B, const Tensor &like);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
