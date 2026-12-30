// location - lean::Location and lean::Transition, the hybrid-automaton steps computed by CORALean
//
// The steps of a location that CORA.cpp's hybrid reach uses, each the oracle's op of that name:
// the guards a set may meet (pot_int), their crossings (guard_groups), the bases of the enclosure
// (calc_basis), the sets whose flow may leave through a hyperplane (check_flow), the interval
// enclosure of the cut by a hyperplane (the dual bound of zonoGirard) and the reset image (jump).
// The flow is x' = A x + B u + c with the input set U.
//
// Syntax:
//           auto hits = lean::Location::pot_int(guards, targets, final_loc, R);
//           lean::ZonoBundle zB = lean::Location::guard_intersect_zono_girard(Bs, R0, R, n, g);
//           lean::Zonotope Z = lean::Transition::jump(W, w, Rg);
//
// Outputs:
//           hits - the (transition, set) pairs whose guard may meet the set
//           zB - the bundle of the cut, a lean set with its error intervals
//           Z - the reset image, a lean zonotope with its error interval
//
// See also: lean/zonotope.h, lean/polytope.h, dynamics/hybrid_automaton/location/location.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6
// Written:       09-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA.cpp only: the wrapper of the oracle, CORA has no such class

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {
// Locations ---------------------------------------------------------------------------------------

/// The flow of a location: x' = A x + B u + c, u in U (B, c and U are optional).
struct Flow {
    /// The matrix A of the flow.
    cora::Tensor A;
    /// The matrix B of the flow, if it has one.
    std::optional<cora::Tensor> B;
    /// The offset c of the flow, if it has one.
    std::optional<cora::Tensor> c;
    /// The input set U of the flow, if it has one.
    std::optional<cora::sets::Zonotope> U;
};

/// A location of a hybrid automaton: its flow, invariant and transitions.
struct Location {
    /// The (transition, set) pairs, 0-based, whose guard may meet the set; the transitions into
    /// final_loc are skipped (`location.potInt`).
    static std::vector<std::vector<int64_t>>
    pot_int(const std::vector<cora::sets::Polytope> &guards, const std::vector<int64_t> &targets,
            int64_t final_loc, const std::vector<cora::sets::Zonotope> &R);

    /// The crossings of the hits, `[transition, sets...]` each, in CORA's order: the hits of each
    /// guard, split at the gaps of the set indices (`location.guardGroups`).
    static std::vector<std::vector<int64_t>>
    guard_groups(const std::vector<std::vector<int64_t>> &hits);

    /// One basis per entry of `enclose`, "box" or "pca" (`location.calcBasis`); "flow" has no float
    /// definition. "pca" takes the sets R of the crossing and, for a hyperplane guard, its normal.
    static std::vector<cora::Tensor>
    calc_basis(int64_t n, const std::vector<std::string> &enclose,
               const std::vector<cora::sets::Zonotope> &R = {},
               const std::optional<cora::Tensor> &normal = std::nullopt);

    /// The indices of the sets that are not certified to have no outward flow through the
    /// hyperplane normal'x = d (`location.checkFlow`).
    static std::vector<int64_t> check_flow(const Flow &flow, const cora::Tensor &normal, double d,
                                           const std::vector<cora::sets::Zonotope> &R);

    /// A guard or an invariant of n states on the wire: a polytope, or the constraints of a level
    /// set (without an element type).
    static Wire region(const cora::dynamics::Region &region, int64_t n);

    /// Per set of R, whether no stay of positive length leaves through the guard of a location with
    /// the flow of sys and the input set U (`location.guardInward`); the sets split `split` times.
    static std::vector<bool>
    guard_inward(const cora::dynamics::NonlinearSys &sys, const cora::dynamics::Region &invariant,
                 const cora::dynamics::Region &guard, const std::vector<cora::sets::Zonotope> &R,
                 int64_t split = 0, const std::optional<cora::sets::Zonotope> &U = {});

    /// The normal of the guard hyperplane normal'x = d out of the invariant and its offset
    /// (`location.guardOrient`); none where neither side is certified.
    static std::optional<std::pair<cora::Tensor, double>>
    guard_orient(const cora::sets::Polytope &invariant, const cora::Tensor &normal, double d);

    /// A crossing of x' = A x + v, v in V, pinned to a time point (`location.pinCrossing`): the
    /// windows are bundles of counts[j] of `sets` and `stops` at [starts, ends], P0 the set at the
    /// start; the set on the plane and the times, none where it is not pinned.
    static std::optional<std::pair<ZonoBundle, std::pair<double, double>>>
    pin_crossing(const cora::Tensor &A, const cora::sets::Zonotope &V, const cora::Tensor &normal,
                 double gamma, double dt, const std::vector<cora::sets::Zonotope> &P0,
                 const std::vector<int64_t> &counts, const std::vector<cora::sets::Zonotope> &sets,
                 const std::vector<cora::sets::Zonotope> &stops, const std::vector<double> &starts,
                 const std::vector<double> &ends);

    /// The bundle with one box per basis of the cut of R0 and R by the hyperplane normal'x =
    /// gamma (`location.guardIntersect_zonoGirard`).
    static ZonoBundle guard_intersect_zono_girard(const std::vector<cora::Tensor> &Bs,
                                                  const cora::sets::Zonotope &R0,
                                                  const std::vector<cora::sets::Zonotope> &R,
                                                  const cora::Tensor &normal, double gamma);

    /// The bundle with one box per basis of the parallelotope of the sets cut by the polytope
    /// guard, each cut boxed by the method box ("fm" with fm_passes passes, "cert", or "both";
    /// `location.guardIntersect_nondetGuard`).
    static ZonoBundle guard_intersect_nondet_guard(const std::vector<cora::Tensor> &Bs,
                                                   const cora::sets::Zonotope &R0,
                                                   const std::vector<cora::sets::Zonotope> &R,
                                                   const cora::sets::Polytope &guard,
                                                   int64_t fm_passes,
                                                   const std::string &box = "fm");

    /// The same for the sets reduced to guard_order and cut one by one
    /// (`location.guardIntersect_conZonotope`).
    static ZonoBundle guard_intersect_con_zonotope(const std::vector<cora::Tensor> &Bs,
                                                   const cora::sets::Zonotope &R0,
                                                   const std::vector<cora::sets::Zonotope> &R,
                                                   const cora::sets::Polytope &guard,
                                                   int64_t guard_order, int64_t fm_passes,
                                                   const std::string &box = "fm");
};


// Guard cuts and transitions ----------------------------------------------------------------------

/// The member of one basis of a guard cut: the box of the cut in the basis and the zonotope.
struct GuardCutMember {
    /// The ends of the box.
    std::vector<double> lo, hi;
    /// The member of the bundle.
    Zonotope Z;
};

/// What a guard cut computes in one basis.
struct GuardCutBasis {
    /// The constrained zonotopes in the basis that the box is taken of (none for ZonoGirard).
    std::vector<ConZonotope> cuts;
    /// The member, none where the basis certainly has none.
    std::optional<GuardCutMember> member;
};

/// The fields of a request that name a guard intersection: the method, its box and its bases.
void guard_method_fields(const cora::dynamics::alg::GuardIntersect &method,
                         std::vector<Operand> &fields);

/// CORALean's Location.guardCutFloat on a polytope guard (`location.guardCut`): the bundles `sets`
/// cut by `method`, per basis of its enclose.
std::vector<GuardCutBasis> guard_cut(const std::vector<std::vector<cora::sets::Zonotope>> &sets,
                                     const cora::sets::Polytope &guard,
                                     const cora::dynamics::alg::GuardIntersect &method);

/// A transition between two locations: guard, reset and target.
struct Transition {
    /// W Rg + w (`transition.jump`).
    static Zonotope jump(const cora::Tensor &W, const cora::Tensor &w,
                         const cora::sets::Zonotope &Rg);
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
