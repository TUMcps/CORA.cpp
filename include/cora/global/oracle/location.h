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
// See also: lean/zonotope.h, lean/polytope.h, hybrid_dynamics/location/location.h

// Authors:       Claude Sonnet 5.5
// Written:       09-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the wrapper of the oracle, CORA has no such class

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::lean {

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

    /// The bundle with one interval per basis of the cut of R0 and R by the hyperplane normal'x =
    /// gamma (`location.guardIntersect_zonoGirard`).
    static ZonoBundle guard_intersect_zono_girard(const std::vector<cora::Tensor> &Bs,
                                                  const cora::sets::Zonotope &R0,
                                                  const std::vector<cora::sets::Zonotope> &R,
                                                  const cora::Tensor &normal, double gamma);

    /// The bundle with one interval per basis of the parallelotope of the sets cut by the polytope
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

/// A transition between two locations: guard, reset and target.
struct Transition {
    /// W Rg + w (`transition.jump`).
    static Zonotope jump(const cora::Tensor &W, const cora::Tensor &w,
                         const cora::sets::Zonotope &Rg);
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
