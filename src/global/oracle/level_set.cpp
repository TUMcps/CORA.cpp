// level_set - lean::level_set_intersect_sound, CORALean's operations of a level set
//
// See also: lean/request.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle's levelSet operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/level_set.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The tree of f over n states as the oracle reads it.
Json aux_tree(const cora::tensor::Expr &f, int64_t n) {
    return Json::parse(f.to_json(int(n), [](double x) { return Tensor::encode(x); }));
}

/// The interval lo, hi of a reply.
cora::sets::Interval aux_box(const Reply &r) {
    return {r.get<Tensor>("lo").gather().squeeze(-1), r.get<Tensor>("hi").gather().squeeze(-1)};
}

/// The intersection of a reply: empty, the box or the set.
LevelSetIntersection aux_intersection(const Reply &r) {
    if (r.get<bool>("empty")) {
        return std::nullopt;
    }
    if (r.get<bool>("box")) {
        return aux_box(r);
    }
    return r.get<PolyZonotope>("Z");
}

} // namespace


// ===========================================  MAIN  =========================================== //

LevelSetIntersection level_set_intersect_sound(const cora::tensor::Expr &f,
                                               const cora::sets::PolyZonotope &S, double tol) {
    // 1. the tree, the set and the tolerance
    const Reply r = ask("levelSet.intersectSound", {{"n", S.dim()},
                                                    {"f", Wire(aux_tree(f, S.dim()), "")},
                                                    {"S", PolyZonotope(S)},
                                                    {"tol", tol}});
    // 2. empty, the box or the set
    return aux_intersection(r);
}

LevelSetIntersection level_set_guard_intersect(const cora::tensor::Expr &f,
                                               const std::vector<cora::sets::Zonotope> &R,
                                               double tol) {
    // 1. the tree, the sets and the tolerance
    const int64_t n = R.front().dim();
    const Reply r =
        ask("location.guardIntersect_levelSet", {{"n", n},
                                                 {"f", Wire(aux_tree(f, n), "")},
                                                 {"R", std::vector<Zonotope>(R.begin(), R.end())},
                                                 {"tol", tol}});
    // 2. empty, the box or the set
    return aux_intersection(r);
}

std::optional<cora::sets::Interval>
level_set_tighten_domain(const std::vector<cora::tensor::Expr> &constraints,
                         const cora::sets::Interval &I) {
    // 1. the trees and the box
    const int64_t n = I.inf().shape()[0];
    Json trees = Json::array();
    for (const cora::tensor::Expr &f : constraints) {
        trees.push(aux_tree(f, n));
    }
    const Reply r = ask("levelSet.tightenDomain", {{"n", n},
                                                   {"constraints", Wire(trees, "")},
                                                   {"lo", Tensor(I.inf().expand_dims(-1))},
                                                   {"hi", Tensor(I.sup().expand_dims(-1))}});
    // 2. empty, or the cut box
    if (r.get<bool>("empty")) {
        return std::nullopt;
    }
    return aux_box(r);
}

LevelSetBoxDecision level_set_decide_box(const std::vector<cora::tensor::Expr> &constraints,
                                         const std::vector<cora::sets::CompOp> &ops,
                                         const cora::sets::Interval &I, double tol) {
    // 1. the constraints, the box and the tolerance
    const int64_t n = I.inf().shape()[0];
    Json list = Json::array();
    for (std::size_t i = 0; i < constraints.size(); ++i) {
        Json item = Json::object();
        item.set("f", aux_tree(constraints[i], n))
            .set("op", ops[i] == cora::sets::CompOp::le   ? "le"
                       : ops[i] == cora::sets::CompOp::lt ? "lt"
                                                          : "eq");
        list.push(std::move(item));
    }
    const Reply r = ask("levelSet.decideBox", {{"n", n},
                                               {"constraints", Wire(list, "")},
                                               {"lo", Tensor(I.inf().expand_dims(-1))},
                                               {"hi", Tensor(I.sup().expand_dims(-1))},
                                               {"tol", tol}});
    // 2. the ranges and the verdicts
    LevelSetBoxDecision out;
    for (const Reply &value : r.list("values")) {
        if (value.is_null()) {
            out.values.emplace_back(std::nullopt);
        } else {
            out.values.emplace_back(std::pair{value.get<Tensor>("lo").gather().squeeze(-1),
                                              value.get<Tensor>("hi").gather().squeeze(-1)});
        }
    }
    out.contains = r.get<bool>("contains");
    out.is_intersecting = r.get<bool>("isIntersecting");
    return out;
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
