// analyzer - the wire form of the propositions, signals, reachable sets and RTL formulas
//
// See also: lean/analyzer.h

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/analyzer.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/json.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/rtl.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"

#include "cora/global/error.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/stl.h"
#include "cora/global/oracle/tensor.h"
#include "specification/private/priv_step_interval.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace cora::specification;

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box a set holds; raises for any other class.
const sets::Interval &aux_box(const sets::Set &S) {
    if (!S.is<sets::Interval>()) {
        CORA_FAIL(Error::not_supported, "the oracle's analyzers read boxes only");
    }
    return S.as<sets::Interval>();
}

/// A list of integers, each shifted by `by`.
Json aux_ints(const std::vector<int64_t> &v, int64_t by) {
    Json a = Json::array();
    for (const int64_t k : v) {
        a.push(Json(k + by));
    }
    return a;
}

/// A finite signal with the code of each value.
template <class V>
Json aux_finite(const FiniteSignal<V> &s) {
    Json time = Json::array(), value = Json::array();
    for (const double t : s.time()) {
        time.push(Tensor::encode(t));
    }
    for (const V v : s.value()) {
        value.push(Json(static_cast<int64_t>(v)));
    }
    Json j = Json::object();
    return j.set("time", std::move(time)).set("value", std::move(value));
}

/// Signals by name.
template <class V>
Json aux_signals(const std::map<std::string, FiniteSignal<V>> &sigs) {
    Json j = Json::object();
    for (const auto &[name, s] : sigs) {
        j.set(name, aux_finite(s));
    }
    return j;
}

/// A node {"args", "op", more...} of a formula, the members in alphabetical order.
Json aux_rtl_node(const char *op, std::vector<Json> args) {
    Json list = Json::array();
    for (Json &a : args) {
        list.push(std::move(a));
    }
    Json j = Json::object();
    return j.set("args", std::move(list)).set("op", op);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The formulas and propositions -------------------------------------------------------------------

Json rtl_json(const Rtl &psi) {
    // a node per connective, an STL formula at each leaf
    switch (psi.kind()) {
    case RtlKind::all:
        return aux_rtl_node("all", {stl_json(psi.formula())});
    case RtlKind::and_:
        return aux_rtl_node("and", {rtl_json(psi.lhs()), rtl_json(psi.rhs())});
    case RtlKind::or_:
        return aux_rtl_node("or", {rtl_json(psi.lhs()), rtl_json(psi.rhs())});
    case RtlKind::next:
        return aux_rtl_node("next", {rtl_json(psi.lhs())}).set("time", Tensor::encode(psi.time()));
    }
    CORA_FAIL(Error::report_to_dev, "a formula of an RTL kind the wire form does not know");
}

Json online_json(const Stl &phi) {
    // a leaf by its name, a connective by its operands
    Json j = Json::object();
    switch (phi.kind()) {
    case StlKind::true_:
        return j.set("op", "true");
    case StlKind::false_:
        return j.set("op", "false");
    case StlKind::proposition:
        return j.set("name", phi.name()).set("op", "ap");
    case StlKind::not_:
        return aux_rtl_node("not", {online_json(phi.lhs())});
    case StlKind::and_:
        return aux_rtl_node("and", {online_json(phi.lhs()), online_json(phi.rhs())});
    case StlKind::or_:
        return aux_rtl_node("or", {online_json(phi.lhs()), online_json(phi.rhs())});
    case StlKind::until: {
        // the window first: "I" sorts before "args"
        const Json node = aux_rtl_node("until", {online_json(phi.lhs()), online_json(phi.rhs())});
        return j.set("I", stl_json(phi.interval())).set("args", node.at("args")).set("op", "until");
    }
    default:
        CORA_FAIL(Error::not_supported,
                  "the online analyzer's wire form reads propositions, not " + phi.to_string());
    }
}

Json aps_json(const std::map<std::string, AtomicProposition> &aps) {
    Json list = Json::array();
    for (const auto &[name, ap] : aps) {
        Json j = Json::object();
        j.set("dims", aux_ints(ap.dims(), 0)).set("locs", aux_ints(ap.locs(), 1));
        list.push(j.set("name", name).set("set", Interval(aux_box(ap.set())).to_json()));
    }
    return list;
}


// The signals -------------------------------------------------------------------------------------

Json finite_json(const FiniteSignal<bool> &s) { return aux_finite(s); }

Json finite_json(const FiniteSignal<Kleene> &s) { return aux_finite(s); }

Json signals_json(const std::map<std::string, FiniteSignal<bool>> &sigs) {
    return aux_signals(sigs);
}

Json signals_json(const std::map<std::string, FiniteSignal<Kleene>> &sigs) {
    return aux_signals(sigs);
}


// The reachable sets ------------------------------------------------------------------------------

Json branch_json(const dynamics::ReachSet<sets::Set> &R) {
    // each step: the box over the closed time interval of the step
    Json sets = Json::array();
    for (std::size_t k = 0; k < R.time_interval.size(); ++k) {
        const StlInterval I = priv_step_interval(R, k);
        Json step = Json::object();
        step.set("hi", Tensor::encode(I.upper())).set("lo", Tensor::encode(I.lower()));
        sets.push(step.set("set", Interval(aux_box(R.time_interval[k])).to_json()));
    }
    Json j = Json::object();
    j.set("loc", Json(R.location + 1)).set("parent", Json(R.parent + 1));
    return j.set("sets", std::move(sets));
}

Json reach_json(const std::vector<dynamics::ReachSet<sets::Set>> &R) {
    Json list = Json::array();
    for (const auto &branch : R) {
        list.push(branch_json(branch));
    }
    return list;
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
