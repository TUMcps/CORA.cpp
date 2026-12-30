// location - lean::Location and lean::Transition, the hybrid-automaton steps computed by CORALean
//
// Each method sends the op of the same name with the flow's fields at the top level of the request
// (A, B, c, U) and reads the answer of the oracle (README, "location. and transition.").
//
// Syntax:
//           auto hits = lean::Location::pot_int(guards, targets, final_loc, R);
//
// Inputs:
//           guards - the guard of every transition, a polytope
//           targets - the target location of every transition
//           final_loc - the location whose transitions are skipped
//           R - the reachable sets of the stay, zonotopes
//
// Outputs:
//           hits - the (transition, set) pairs whose guard may meet the set
//
// See also: request.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6
// Written:       09-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA.cpp only: the wrapper of the oracle, CORA has no such class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/location.h"
#include "cora/dynamics/hybrid_automaton/algorithms/con_zonotope_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/cut_box.h"
#include "cora/dynamics/hybrid_automaton/algorithms/enclose.h"
#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/algorithms/nondet_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/polytope_guard.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The operands of a flow: its fields that are given.
std::vector<Operand> aux_flow(const Flow &flow) {
    std::vector<Operand> operands{{"A", Tensor::from(flow.A)}};
    if (flow.B) {
        operands.push_back({"B", Tensor::from(*flow.B)});
    }
    if (flow.c) {
        operands.push_back({"c", Tensor::from(*flow.c)});
    }
    if (flow.U) {
        operands.push_back({"U", Zonotope(*flow.U)});
    }
    return operands;
}

/// The lean zonotopes of cora zonotopes.
std::vector<Zonotope> aux_lean(const std::vector<cora::sets::Zonotope> &R) {
    return std::vector<Zonotope>(R.begin(), R.end());
}

/// The members every polytope guard op takes: the bases, the sets, the guard and the box method.
std::vector<Operand> aux_cut_operands(const std::vector<cora::Tensor> &Bs,
                                      const cora::sets::Zonotope &R0,
                                      const std::vector<cora::sets::Zonotope> &R,
                                      const cora::sets::Polytope &guard, const std::string &box,
                                      int64_t fm_passes) {
    // the bases cross as lean tensors, then the sets and the guard
    std::vector<Tensor> bases;
    bases.reserve(Bs.size());
    for (const cora::Tensor &B : Bs) {
        bases.push_back(Tensor::from(B));
    }
    std::vector<Operand> operands = {{"Bs", bases},
                                     {"R0", Zonotope(R0)},
                                     {"R", aux_lean(R)},
                                     {"guard", Polytope(guard)},
                                     {"box", box}};
    // the box "cert" has no passes
    if (box != "cert") {
        operands.push_back({"fmPasses", fm_passes});
    }
    return operands;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<int64_t>> Location::pot_int(const std::vector<cora::sets::Polytope> &guards,
                                                    const std::vector<int64_t> &targets,
                                                    int64_t final_loc,
                                                    const std::vector<cora::sets::Zonotope> &R) {
    // the guards and the sets travel as lists; the answer is a list of index pairs
    std::vector<Polytope> lean_guards(guards.begin(), guards.end());
    const Reply r = ask("location.potInt", {{"guards", lean_guards},
                                            {"targets", targets},
                                            {"finalLoc", final_loc},
                                            {"R", aux_lean(R)}});
    return r.get<std::vector<std::vector<int64_t>>>("hits");
}

// The groups come as objects; each is flattened to its transition followed by its sets.
std::vector<std::vector<int64_t>>
Location::guard_groups(const std::vector<std::vector<int64_t>> &hits) {
    const Reply r = ask("location.guardGroups", {{"hits", hits}});
    // one group per object: the transition, then its sets
    std::vector<std::vector<int64_t>> out;
    for (const Reply &g : r.list("groups")) {
        std::vector<int64_t> group{g.get<int64_t>("transition")};
        for (int64_t j : g.get<std::vector<int64_t>>("sets")) {
            group.push_back(j);
        }
        out.push_back(std::move(group));
    }
    return out;
}

std::vector<cora::Tensor> Location::calc_basis(int64_t n, const std::vector<std::string> &enclose,
                                               const std::vector<cora::sets::Zonotope> &R,
                                               const std::optional<cora::Tensor> &normal) {
    Json names = Json::array();
    for (const std::string &s : enclose) {
        names.push(Json(s));
    }
    std::vector<Operand> operands = {{"n", n}, {"enclose", Wire(std::move(names), "")}};
    // "pca" reads the sets and the hyperplane of the guard
    if (!R.empty()) {
        operands.push_back({"R", aux_lean(R)});
    }
    if (normal) {
        Json hyperplane = Json::object();
        hyperplane.set("normal", Tensor::from(*normal).to_json());
        operands.push_back(
            {"hyperplane", Wire(std::move(hyperplane), Tensor::from(*normal).dtype())});
    }
    const Reply r = ask("location.calcBasis", operands);
    std::vector<cora::Tensor> bases;
    for (const Tensor &B : r.get<std::vector<Tensor>>("B")) {
        bases.push_back(B.gather());
    }
    return bases;
}

std::vector<int64_t> Location::check_flow(const Flow &flow, const cora::Tensor &normal, double d,
                                          const std::vector<cora::sets::Zonotope> &R) {
    // the hyperplane is {normal, d}
    Json hyperplane = Json::object();
    hyperplane.set("normal", Tensor::from(normal).to_json()).set("d", Wire(d).json);
    std::vector<Operand> operands = aux_flow(flow);
    operands.push_back({"hyperplane", Wire(std::move(hyperplane), Tensor::from(normal).dtype())});
    operands.push_back({"R", aux_lean(R)});
    return ask("location.checkFlow", operands).get<std::vector<int64_t>>("keep");
}


// The guards of checkFlow ------------------------------------------------------------------------

// A polytope, or one tree and its relation per constraint of a level set.
Wire Location::region(const cora::dynamics::Region &region, int64_t n) {
    if (const auto *P = std::get_if<cora::sets::Polytope>(&region)) {
        return Polytope(*P);
    }
    const auto &G = std::get<cora::sets::LevelSet>(region);
    Json constraints = Json::array();
    for (std::size_t i = 0; i < G.equations().size(); ++i) {
        Json c = Json::object();
        c.set("f", Json::parse(G.equations()[i].to_json(
                       int(n), [](double x) { return Tensor::encode(x); })))
            .set("op", Json(G.comp_ops()[i] == cora::sets::CompOp::eq ? "eq" : "le"));
        constraints.push(std::move(c));
    }
    Json out = Json::object();
    out.set("constraints", std::move(constraints));
    return {std::move(out), ""};
}

// The trees of the flow, the two regions and the sets as polynomial zonotopes.
std::vector<bool> Location::guard_inward(const cora::dynamics::NonlinearSys &sys,
                                         const cora::dynamics::Region &invariant,
                                         const cora::dynamics::Region &guard,
                                         const std::vector<cora::sets::Zonotope> &R, int64_t split,
                                         const std::optional<cora::sets::Zonotope> &U) {
    Json f = Json::array();
    for (const cora::tensor::Expr &e : sys.expressions()) {
        f.push(Json::parse(e.to_json(int(sys.dim()), [](double x) { return Tensor::encode(x); })));
    }
    // the sets as polynomial zonotopes
    std::vector<PolyZonotope> sets;
    sets.reserve(R.size());
    for (const cora::sets::Zonotope &Z : R) {
        sets.emplace_back(cora::sets::PolyZonotope(Z));
    }
    // the elementary functions at precision 8, the default of the settings of roots
    std::vector<Operand> operands = {{"n", sys.dim()},
                                     {"m", sys.input_dim()},
                                     {"f", Wire(std::move(f), "")},
                                     {"invariant", region(invariant, sys.dim())},
                                     {"guard", region(guard, sys.dim())},
                                     {"R", sets},
                                     {"split", split},
                                     {"p", int64_t(8)}};
    if (U) {
        operands.push_back({"U", Zonotope(*U)});
    }
    return ask("location.guardInward", operands).get<std::vector<bool>>("inward");
}

// The invariant and the hyperplane; a null normal where no side is certified.
std::optional<std::pair<cora::Tensor, double>>
Location::guard_orient(const cora::sets::Polytope &invariant, const cora::Tensor &normal,
                       double d) {
    Json hyperplane = Json::object();
    hyperplane.set("normal", Tensor::from(normal).to_json()).set("d", Wire(d).json);
    const Reply r =
        ask("location.guardOrient",
            {{"invariant", Polytope(invariant)},
             {"hyperplane", Wire(std::move(hyperplane), Tensor::from(normal).dtype())}});
    const std::optional<Tensor> n = r.get<std::optional<Tensor>>("normal");
    if (!n) {
        return std::nullopt;
    }
    return std::make_pair(n->gather(), *r.get<std::optional<double>>("d"));
}


// The crossings ----------------------------------------------------------------------------------

// The flow, the hyperplane and the windows of the crossing; a null set where it is not pinned.
std::optional<std::pair<ZonoBundle, std::pair<double, double>>>
Location::pin_crossing(const cora::Tensor &A, const cora::sets::Zonotope &V,
                       const cora::Tensor &normal, double gamma, double dt,
                       const std::vector<cora::sets::Zonotope> &P0,
                       const std::vector<int64_t> &counts,
                       const std::vector<cora::sets::Zonotope> &sets,
                       const std::vector<cora::sets::Zonotope> &stops,
                       const std::vector<double> &starts, const std::vector<double> &ends) {
    // 1. the times as tensors, on the backend of the normal
    const auto times = [&](const std::vector<double> &t) {
        return Tensor::from(cora::Tensor::like(normal, t, {static_cast<int64_t>(t.size())}));
    };
    const Reply r = ask("location.pinCrossing", {{"A", Tensor::from(A)},
                                                 {"V", Zonotope(V)},
                                                 {"normal", Tensor::from(normal)},
                                                 {"gamma", gamma},
                                                 {"dt", dt},
                                                 {"P0", aux_lean(P0)},
                                                 {"counts", counts},
                                                 {"sets", aux_lean(sets)},
                                                 {"stops", aux_lean(stops)},
                                                 {"starts", times(starts)},
                                                 {"ends", times(ends)}});
    // 2. a crossing that is not pinned has no times
    const std::optional<double> start = r.has("start") ? r.get<std::optional<double>>("start")
                                                       : std::nullopt;
    if (!start) {
        return std::nullopt;
    }
    // 3. the set and the times
    return std::make_pair(r.get<ZonoBundle>("zB"),
                          std::make_pair(*start, *r.get<std::optional<double>>("end")));
}


// The guard intersection -------------------------------------------------------------------------

// The bases, the sets, the normal and the offset of the hyperplane.
ZonoBundle Location::guard_intersect_zono_girard(const std::vector<cora::Tensor> &Bs,
                                                 const cora::sets::Zonotope &R0,
                                                 const std::vector<cora::sets::Zonotope> &R,
                                                 const cora::Tensor &normal, double gamma) {
    std::vector<Tensor> bases;
    bases.reserve(Bs.size());
    for (const cora::Tensor &B : Bs) {
        bases.push_back(Tensor::from(B));
    }
    return ask("location.guardIntersect_zonoGirard", {{"Bs", bases},
                                                      {"R0", Zonotope(R0)},
                                                      {"R", aux_lean(R)},
                                                      {"normal", Tensor::from(normal)},
                                                      {"gamma", gamma}})
        .get<ZonoBundle>("zB");
}


// The polytope guards ------------------------------------------------------------------------

// The bases, the sets, the polytope guard, the box method and the passes of the box.
ZonoBundle Location::guard_intersect_nondet_guard(const std::vector<cora::Tensor> &Bs,
                                                  const cora::sets::Zonotope &R0,
                                                  const std::vector<cora::sets::Zonotope> &R,
                                                  const cora::sets::Polytope &guard,
                                                  int64_t fm_passes, const std::string &box) {
    return ask("location.guardIntersect_nondetGuard",
               aux_cut_operands(Bs, R0, R, guard, box, fm_passes))
        .get<ZonoBundle>("zB");
}

ZonoBundle Location::guard_intersect_con_zonotope(const std::vector<cora::Tensor> &Bs,
                                                  const cora::sets::Zonotope &R0,
                                                  const std::vector<cora::sets::Zonotope> &R,
                                                  const cora::sets::Polytope &guard,
                                                  int64_t guard_order, int64_t fm_passes,
                                                  const std::string &box) {
    // the guard order is the reduction of the sets before they are cut
    std::vector<Operand> operands = aux_cut_operands(Bs, R0, R, guard, box, fm_passes);
    operands.push_back({"guardOrder", guard_order});
    return ask("location.guardIntersect_conZonotope", operands).get<ZonoBundle>("zB");
}

void guard_method_fields(const cora::dynamics::alg::GuardIntersect &method,
                         std::vector<Operand> &fields) {
    namespace alg = cora::dynamics::alg;
    const auto boxed = [&](alg::CutBox box, int passes) {
        fields.push_back({"box", box == alg::CutBox::fm     ? "fm"
                                 : box == alg::CutBox::cert ? "cert"
                                                            : "both"});
        if (box != alg::CutBox::cert) {
            fields.push_back({"fmPasses", passes});
        }
    };
    const char *name = "zonoGirard";
    if (const auto *nondet = std::get_if<alg::NondetGuard>(&method)) {
        name = "nondetGuard";
        boxed(nondet->box, nondet->fm_passes);
    } else if (const auto *whole = std::get_if<alg::PolytopeGuard>(&method)) {
        // the cut without a reduction
        return guard_method_fields(whole->cut(), fields);
    } else if (const auto *cut = std::get_if<alg::ConZonotopeGuard>(&method)) {
        name = "conZonotope";
        fields.push_back({"guardOrder", cut->guard_order});
        boxed(cut->box, cut->fm_passes);
    }
    fields.push_back({"guardIntersect", name});
    // the bases, one name each
    Json enclose = Json::array();
    std::visit(
        [&](const auto &m) {
            if constexpr (!requires { m.enclose; }) {
                CORA_FAIL(Error::not_supported,
                          std::string("the oracle has no guard intersection ") + m.name);
            } else {
                for (const alg::Enclose e : m.enclose) {
                    if (e == alg::Enclose::flow) {
                        CORA_FAIL(Error::not_supported, "the guard bases are box and pca");
                    }
                    enclose.push(Json(e == alg::Enclose::box ? "box" : "pca"));
                }
            }
        },
        method);
    fields.push_back({"enclose", Wire(std::move(enclose), "")});
}


std::vector<GuardCutBasis> guard_cut(const std::vector<std::vector<cora::sets::Zonotope>> &sets,
                                     const cora::sets::Polytope &guard,
                                     const cora::dynamics::alg::GuardIntersect &method) {
    // 1. the bundles, each {Zs}, and the dtype of their values
    Json bundles = Json::array();
    std::string dtype;
    for (const std::vector<cora::sets::Zonotope> &bundle : sets) {
        Json members = Json::array();
        for (const cora::sets::Zonotope &Z : bundle) {
            const Wire w{Zonotope(Z)};
            dtype = w.dtype;
            members.push(w.json);
        }
        bundles.push(Json::object().set("Zs", std::move(members)));
    }
    // 2. the guard, the method and its bases
    std::vector<Operand> fields{{"n", sets.front().front().dim()},
                                {"guard", Polytope(guard)},
                                {"R", Wire(std::move(bundles), dtype)}};
    guard_method_fields(method, fields);
    // 3. per basis its cuts, and its box and member or none
    std::vector<GuardCutBasis> out;
    for (const Reply &m : ask("location.guardCut", fields).list("members")) {
        out.push_back({m.get<std::vector<ConZonotope>>("cuts"), std::nullopt});
        if (!m.has("empty")) {
            out.back().member.emplace(GuardCutMember{m.get<Tensor>("lo").gather().data(),
                                                     m.get<Tensor>("hi").gather().data(),
                                                     m.get<Zonotope>("Z")});
        }
    }
    return out;
}


// The reset ---------------------------------------------------------------------------------

// The reset image of the guard-cut set.
Zonotope Transition::jump(const cora::Tensor &W, const cora::Tensor &w,
                          const cora::sets::Zonotope &Rg) {
    return ask("transition.jump",
               {{"W", Tensor::from(W)}, {"w", Tensor::from(w)}, {"Rg", Zonotope(Rg)}})
        .get<Zonotope>("Z");
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
