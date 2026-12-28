// priv - the private functions of location: the reach of a location, its guards and its flow
//
// Not for callers of the class: HybridAutomaton::reach uses them. A reachable set is a zonotope or
// a zonotope bundle (a Set); a guard intersection that is empty is none.
//
// Syntax:
//           LocationResult res = priv_location_reach(loc, R0, t_start, t_final, U, dt, alg, ...);
//
// See also: hybrid_automaton/reach.cpp, location.h

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the declarations of the private functions of location.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/dynamics/dynamics/algorithms/flow.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/cut_box.h"
#include "cora/dynamics/hybrid_automaton/algorithms/enclose.h"
#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

class NonlinearSys;


// The reach of a location -------------------------------------------------------------------------

/// A jump out of a location: the set after the reset, the target, and the time of the jump.
struct GuardJump {
    sets::Set set;
    int64_t target;
    TimeRange time;
};

/// What the reach of one location returns: the reachable sets, the jumps, and whether the
/// specifications held.
struct LocationResult {
    ReachSet<sets::Set> R;
    std::vector<GuardJump> jumps;
    bool verified = true;
};

/// Which sets meet which guards: per hit, the transition and the set index; the sets are
/// time-point sets if `time_point` comes back true.
struct GuardHits {
    std::vector<int64_t> transitions, sets;
    bool time_point = false;
};

/// The input set in the state space, B U + c (U none: c alone), which the flow then adds as the
/// input of the canonical system x' = A x + u; for a nonlinear flow the input set of f itself.
sets::Zonotope priv_state_input(const Location &loc, const std::optional<sets::Zonotope> &U);

/// The flow at the point x (n) with the input at the center of U_state (priv_state_input):
/// A x + center of B U + c, or f(x, u).
/// A LinParamSys flow fails with Error::not_supported, naming `what`.
Tensor priv_flow_at(const Location &loc, const Tensor &x, const sets::Zonotope &U_state);

/// The flow algorithm of the location `index`: the one given for it (one for all, or one per
/// location), else the default of the class of its flow, with taylor_terms 10.
alg::FlowAlgorithm priv_flow_of(const Location &loc, int64_t index, const alg::HybridStandard &alg);

/// The specifications that apply in the location: an unsafe set only if it meets the invariant.
std::vector<specification::Specification>
priv_active_specs(const Location &loc, const std::vector<specification::Specification> &specs);

/// The reach of one location from R0 at the times t_start up to t_final with the input set U (of
/// The flow's B), the specifications `specs` that hold there, and no jumps into final_locations.
LocationResult priv_location_reach(const Location &loc, int64_t index, const sets::Set &R0,
                                   const TimeRange &t_start, double t_final,
                                   const std::optional<sets::Zonotope> &U, double time_step,
                                   const alg::HybridStandard &alg,
                                   const std::vector<specification::Specification> &specs,
                                   const std::vector<int64_t> &final_locations);


// The guards --------------------------------------------------------------------------------------

/// Whether a set (zonotope, bundle or polynomial zonotope) meets a polytope: false only if it lies
/// strictly beyond a row (priv_meets_polytope.cpp).
bool priv_meets(const sets::Polytope &P, const sets::Set &S);

/// The same for an invariant or a guard that is a polytope or a level set (approximate test with
/// The tolerance 1e-8): the level set evaluates its constraints over the interval enclosure of
/// The set.
bool priv_meets(const Region &R, const sets::Set &S);

/// Whether the region is certainly empty: a polytope by its constraints, a level set by the range
/// of one constraint over the whole space.
bool priv_region_empty(const Region &R);

/// Whether the point c (n) lies in the region, up to 100 eps.
bool priv_region_contains(const Region &R, const Tensor &c);

/// Whether the set may meet the polytope of C: no row lies strictly beyond it (an equality is its
/// two rows).
bool priv_may_meet(const sets::Polytope::Constraints &C, const sets::Set &S);

/// The guards that the sets of R meet: every set that is not certified disjoint from a guard.
GuardHits priv_pot_int(const Location &loc, const ReachSet<sets::Set> &R,
                       const std::vector<int64_t> &final_locations);

/// A crossing read at a time point: the one set of `R` with its time, and its hit.
struct PinnedCrossing {
    ReachSet<sets::Set> R;
    GuardHits hits;
};

/// The crossing of the hits as the time-point set of the step where a hyperplane is crossed,
/// enlarged by the way of the flow in the time that the crossing may be off; none without a proof
/// that every run crosses there (then all sets of the hits stand for the crossing).
std::optional<PinnedCrossing> priv_pin_crossing(const Location &loc, const ReachSet<sets::Set> &R,
                                                const GuardHits &hits,
                                                const sets::Zonotope &U_state,
                                                bool check_flow = true);

/// One crossing of a guard: the transition and the indices of its sets, without gaps.
struct GuardGroup {
    int64_t transition;
    std::vector<int64_t> sets;
};

/// The hits of each guard (in the order of the guard numbers), split at every gap; the first part
/// of a split goes to the front of the list.
std::vector<GuardGroup> priv_guard_groups(const GuardHits &hits);

/// The enclosures of the hit guards, one per group of neighbouring sets that meet the same guard:
/// The transition, the first and the last set index, the set.
struct GuardIntersection {
    int64_t transition, first, last;
    sets::Set set;
};
std::vector<GuardIntersection> priv_guard_intersect(const Location &loc, const GuardHits &hits,
                                                    const ReachSet<sets::Set> &R,
                                                    const sets::Zonotope &U_state,
                                                    const alg::GuardIntersect &method,
                                                    bool check_flow = true, bool dense = false);

/// The orthogonal bases of the enclosure, one per method of `enclose`.
std::vector<Tensor> priv_calc_basis(const Location &loc, const std::vector<sets::Set> &R,
                                    const sets::Polytope &guard,
                                    const std::vector<alg::Enclose> &enclose,
                                    const sets::Zonotope &U_state);

/// The principal axes of the generators, projected on the hyperplane with the normal (empty: not),
/// by decreasing length: an orthogonal matrix (n, n) row by row.
std::vector<double> priv_pca_basis(std::vector<std::vector<double>> generators,
                                   const std::vector<double> &normal, int64_t n);

/// The sets whose flow may point into the hyperplane guard: of a linear flow the normal is turned
/// by an invariant row (none: no set is left out) and a set is left out if its flow is certified
/// strictly inward; of a nonlinear flow a set is left out if priv_flow_inward.
std::vector<sets::Set> priv_check_flow(const Location &loc, const sets::Polytope &guard,
                                       const std::vector<sets::Set> &R,
                                       const sets::Zonotope &U_state);

/// The same for a level set guard.
std::vector<sets::Set> priv_check_flow(const Location &loc, const sets::LevelSet &guard,
                                       const std::vector<sets::Set> &R,
                                       const sets::Zonotope &U_state);

/// The same for the linear flow and the hyperplane a'x = d with the outward normal a.
std::vector<sets::Set> priv_check_flow_outward(const Location &loc, const Tensor &a, double d,
                                               const std::vector<sets::Set> &R,
                                               const sets::Zonotope &U_state);

/// Whether the flow certainly points into the invariant wherever the set Z meets the guard: a
/// function <= 0 on the invariant and >= 0 on the guard certainly falls along the flow where it is
/// 0 in the box of Z, or of every piece of Z split up to the depth (priv_all_pieces).
bool priv_flow_inward(const Region &invariant, const NonlinearSys &sys,
                      const std::optional<sets::Zonotope> &U, const Region &guard,
                      const sets::Zonotope &Z, int depth = 0);

/// The enclosures of the guard intersection of the sets R per basis, by the zonotope/hyperplane
/// cut, the uncertain guard and the constrained zonotope methods; none if it is empty.
std::optional<sets::Set> priv_guard_intersect_zono_girard(const std::vector<sets::Set> &R,
                                                          const sets::Polytope &guard,
                                                          const std::vector<Tensor> &B,
                                                          bool dense = false);
std::optional<sets::Set> priv_guard_intersect_nondet_guard(const std::vector<sets::Set> &R,
                                                           const sets::Polytope &guard,
                                                           const std::vector<Tensor> &B,
                                                           alg::CutBox box, int fm_passes,
                                                           bool dense = false);
std::optional<sets::Set> priv_guard_intersect_con_zonotope(const std::vector<sets::Set> &R,
                                                           const sets::Polytope &guard,
                                                           const std::vector<Tensor> &B,
                                                           int guard_order, alg::CutBox box,
                                                           int fm_passes, bool dense = false);

/// A crossing of a hyperplane as the methods without an intersection see it: the set before it,
/// the sets over its steps, the step size and the number of steps.
struct HyperplaneCrossing {
    sets::Zonotope start;
    sets::Interval over;
    double time_step;
    int steps;
};

/// The start set of the crossing mapped onto the guard along the flow.
sets::Set priv_guard_intersect_hyperplane_map(const Location &loc, const HyperplaneCrossing &K,
                                              const sets::Polytope &guard,
                                              const sets::Zonotope &U_state,
                                              const alg::HyperplaneMap &method);

/// The start set of the crossing flattened in front of the guard, taken across in one step.
sets::Set priv_guard_intersect_pancake(const Location &loc, const HyperplaneCrossing &K,
                                       const sets::Polytope &guard, const sets::Zonotope &U_state,
                                       const alg::Pancake &method);

/// Whether the method maps the set before the crossing, instead of cutting the sets over it.
bool priv_maps_start(const alg::GuardIntersect &method);

/// The sets of the location cut by its invariant where they may leave it; a last set over a step
/// that misses the invariant is dropped.
void priv_cut_by_invariant(const Location &loc, ReachSet<sets::Set> &R);

/// The zonotope projected orthogonally onto the hyperplane of the guard.
sets::Zonotope priv_onto_guard(const sets::Zonotope &Z, const sets::Polytope &guard);

/// The enclosure of a level set guard crossing; none if empty.
std::optional<sets::Set> priv_guard_intersect_level_set(const std::vector<sets::Set> &R,
                                                        const sets::LevelSet &guard);


// Boxes and bundles -------------------------------------------------------------------------------

/// The interval of a cut of a set by a polytope guard by the method (see alg::CutBox); empty if the
/// cut has no point.
sets::Interval priv_box_cut(const sets::ConZonotope::Cut &cut, alg::CutBox box, int fm_passes);

/// An interval as the vectors of its lower and its upper ends.
using Box = std::pair<std::vector<double>, std::vector<double>>;

/// The zonotope of an interval, or of [lo, hi] (the vectors like `like`); dense keeps a generator
/// per axis, a flat axis too, else the axes without a radius are dropped.
sets::Zonotope priv_box_zonotope(const sets::Interval &box, bool dense);
sets::Zonotope priv_box_zonotope(const std::vector<double> &lo, const std::vector<double> &hi,
                                 const Tensor &like, bool dense);

/// The interval [-r, r] of (I - B B') x over the states x of the sets R, for a basis that is
/// orthogonal only up to rounding; none where B B' = I exactly.
std::optional<sets::Zonotope> priv_defect(const Tensor &basis, const std::vector<sets::Set> &R,
                                          bool dense);

/// The zonotopes of a set: itself, or those of a bundle.
std::vector<sets::Zonotope> priv_zonotopes(const sets::Set &S);

/// One zonotope as itself, several as their bundle.
sets::Set priv_bundle(std::vector<sets::Zonotope> parts);

/// The orthonormal basis (n, n) that Gram-Schmidt makes of the column a and the axes: the first
/// column is a / |a| (a matrix like a).
Tensor priv_basis_of(const Tensor &a);

/// Whether the guard is a hyperplane, maybe with inequalities, given by an equality; two opposite
/// inequalities are a slab cut by its rows, as their distance is known only up to a tolerance.
bool priv_is_hyperplane(const sets::Polytope &guard);

/// The unit normal and offset of a hyperplane guard (its first equality).
std::pair<Tensor, double> priv_hyperplane(const sets::Polytope &guard);

/// The matrix A of a LinearSys flow; a LinParamSys has none to evaluate, nor a NonlinearSys, so
/// `what` fails with Error::not_supported.
const Tensor &priv_flow_matrix(const Location &loc);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
