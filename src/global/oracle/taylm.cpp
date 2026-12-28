// taylm - lean::Taylm: each op sends the model (and its second operand) and reads the model back
//
// A model goes as {"vars", "maxOrder", "terms": [{"c", "e"}], "rem": {"inf", "sup"}}, the
// coefficients and the remainder as exact texts; the response has the error interval "Ierr" as
// well.
//
// Syntax:
//           see cora/global/oracle/taylm.h
//
// See also: lean/request.h

// Authors:       Claude Opus 5.5
// Written:       20-November-2026
// Last update:   15-December-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle's `taylm.*` ops

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/taylm.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zonotope/zonotope.h"

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The interval [lo, hi] as {"inf", "sup"} texts.
Json aux_interval(const std::array<double, 2> &I) {
    Json j = Json::object();
    j.set("inf", Tensor::encode(I[0])).set("sup", Tensor::encode(I[1]));
    return j;
}

/// The interval {"inf", "sup"} of a reply.
std::array<double, 2> aux_read_interval(const Reply &reply) {
    return {reply.get<double>("inf"), reply.get<double>("sup")};
}

/// The model as an operand.
Wire aux_wire(const Taylm &T) { return {T.to_json(), dtype()}; }

/// The models as an array operand.
Wire aux_wire(const std::vector<Taylm> &T) {
    Json list = Json::array();
    for (const Taylm &t : T) {
        list.push(t.to_json());
    }
    return {std::move(list), dtype()};
}

/// The matrix of models as an array of rows.
Wire aux_wire(const std::vector<std::vector<Taylm>> &A) {
    Json rows = Json::array();
    for (const std::vector<Taylm> &row : A) {
        rows.push(aux_wire(row).json);
    }
    return {std::move(rows), dtype()};
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The model ----------------------------------------------------------------------------------

Taylm::Taylm(const cora::sets::Taylm &T)
    : vars_(T.num_vars()), max_order_(T.max_order()),
      terms_(T.get_coef().begin(), T.get_coef().end()), rem_(T.remainder()) {}

Json Taylm::to_json() const {
    // each term as its coefficient's text and its exponents
    Json terms = Json::array();
    for (const auto &[m, c] : terms_) {
        Json e = Json::array();
        for (const int x : m) {
            e.push(int64_t(x));
        }
        Json term = Json::object();
        term.set("c", Tensor::encode(c)).set("e", std::move(e));
        terms.push(std::move(term));
    }
    Json j = Json::object();
    j.set("vars", vars_).set("maxOrder", int64_t(max_order_)).set("terms", std::move(terms));
    j.set("rem", aux_interval(rem_));
    return j;
}

// the reply's model, its terms in the oracle's order
Taylm Taylm::from_reply(const Reply &reply) { return from_model(reply.member("T")); }

Taylm Taylm::from_model(const Reply &T) {
    Taylm out;
    out.vars_ = T.get<int64_t>("vars");
    out.max_order_ = int(T.get<int64_t>("maxOrder"));
    for (const Reply &term : T.list("terms")) {
        cora::sets::Taylm::Monomial m;
        for (const int64_t e : term.get<std::vector<int64_t>>("e")) {
            m.push_back(int(e));
        }
        out.terms_.emplace_back(std::move(m), term.get<double>("c"));
    }
    out.rem_ = aux_read_interval(T.member("rem"));
    out.err_ = aux_read_interval(T.member("Ierr"));
    return out;
}


// Sums ---------------------------------------------------------------------------------------

Taylm Taylm::plus(const Taylm &Q) const {
    return from_reply(ask("taylm.plus", {{"T", aux_wire(*this)}, {"Q", aux_wire(Q)}}));
}
Taylm Taylm::plus(double s) const {
    return from_reply(ask("taylm.plus", {{"T", aux_wire(*this)}, {"s", s}}));
}
Taylm Taylm::minus(const Taylm &Q) const {
    return from_reply(ask("taylm.minus", {{"T", aux_wire(*this)}, {"Q", aux_wire(Q)}}));
}
Taylm Taylm::minus(double s) const {
    return from_reply(ask("taylm.minus", {{"T", aux_wire(*this)}, {"s", s}}));
}
Taylm Taylm::uminus() const { return from_reply(ask("taylm.uminus", {{"T", aux_wire(*this)}})); }
Taylm Taylm::uplus() const { return from_reply(ask("taylm.uplus", {{"T", aux_wire(*this)}})); }


// Products -----------------------------------------------------------------------------------

Taylm Taylm::times(const Taylm &Q, int max_order) const {
    return from_reply(
        ask("taylm.times",
            {{"T", aux_wire(*this)}, {"Q", aux_wire(Q)}, {"maxOrder", int64_t(max_order)}}));
}
Taylm Taylm::times(double s) const {
    return from_reply(ask("taylm.times", {{"T", aux_wire(*this)}, {"s", s}}));
}
Taylm Taylm::power(int k) const {
    return from_reply(ask("taylm.power", {{"T", aux_wire(*this)}, {"k", int64_t(k)}}));
}


// The range ----------------------------------------------------------------------------------

std::array<double, 2> Taylm::bounds() const {
    const Interval I = ask("taylm.interval", {{"T", aux_wire(*this)}}).get<Interval>("I");
    const auto [lo, hi] = I.gather();
    return {lo.data()[0], hi.data()[0]};
}
std::array<double, 2> Taylm::bounds(const std::string &method, double eps) const {
    // the oracle takes a tolerance of the branch and bound only, and refuses an unknown method
    std::vector<Operand> operands{{"T", aux_wire(*this)}, {"method", method}};
    if (method.rfind("bnb", 0) == 0) {
        operands.push_back({"eps", eps});
    }
    const Interval I = ask("taylm.interval", operands).get<Interval>("I");
    const auto [lo, hi] = I.gather();
    return {lo.data()[0], hi.data()[0]};
}
Taylm Taylm::reexpand(const Tensor &m, const Tensor &r) const {
    return from_reply(ask("taylm.reexpand", {{"T", aux_wire(*this)}, {"m", m}, {"r", r}}));
}


// The functions ------------------------------------------------------------------------------

Taylm Taylm::function(const std::string &op) const {
    return from_reply(ask(("taylm." + op).c_str(), {{"T", aux_wire(*this)}}));
}

Taylm Taylm::rdivide(const Taylm &Q, bool matrix) const {
    return from_reply(ask(matrix ? "taylm.mrdivide" : "taylm.rdivide",
                          {{"T", aux_wire(*this)}, {"Q", aux_wire(Q)}}));
}
Taylm Taylm::rdivide(double s, bool matrix) const {
    return from_reply(
        ask(matrix ? "taylm.mrdivide" : "taylm.rdivide", {{"T", aux_wire(*this)}, {"s", s}}));
}
Taylm Taylm::rdivide(double s, const Taylm &Q, bool matrix) {
    return from_reply(
        ask(matrix ? "taylm.mrdivide" : "taylm.rdivide", {{"s", s}, {"Q", aux_wire(Q)}}));
}


// The lists and matrices ---------------------------------------------------------------------

std::vector<Taylm> Taylm::empty(int64_t n) {
    std::vector<Taylm> out;
    const Reply reply = ask("taylm.empty", {{"n", n}});
    for (const Reply &model : reply.list("T")) {
        out.push_back(from_model(model));
    }
    return out;
}

bool Taylm::representsa(const std::vector<Taylm> &T, const std::string &type) {
    return ask("taylm.representsa", {{"T", aux_wire(T)}, {"type", type}}).get<bool>("value");
}

double Taylm::support_function(const std::vector<Taylm> &T, const Tensor &dir,
                               const std::string &type) {
    return ask("taylm.supportFunc", {{"T", aux_wire(T)}, {"dir", dir}, {"type", type}})
        .get<double>("value");
}

Taylm Taylm::sum(const std::vector<Taylm> &T) {
    return from_reply(ask("taylm.sum", {{"T", aux_wire(T)}}));
}
Taylm Taylm::prod(const std::vector<Taylm> &T) {
    return from_reply(ask("taylm.prod", {{"T", aux_wire(T)}}));
}
Taylm Taylm::trace(const std::vector<std::vector<Taylm>> &A) {
    return from_reply(ask("taylm.trace", {{"A", aux_wire(A)}}));
}
Taylm Taylm::det(const std::vector<std::vector<Taylm>> &A) {
    return from_reply(ask("taylm.det", {{"A", aux_wire(A)}}));
}


// Affine arithmetic --------------------------------------------------------------------------

std::vector<Taylm> Taylm::affine(const cora::sets::Interval &I) {
    std::vector<Taylm> out;
    for (const Reply &Y : ask("taylm.affine", {{"I", Interval(I)}}).list("Y")) {
        out.push_back(from_model(Y));
    }
    return out;
}


// The polynomial zonotopes ---------------------------------------------------------------------

std::vector<Taylm> Taylm::from_poly_zonotope(const cora::sets::PolyZonotope &P, int max_order) {
    std::vector<Taylm> out;
    for (const Reply &T :
         ask("taylm.fromPolyZonotope", {{"P", PolyZonotope(P)}, {"maxOrder", int64_t(max_order)}})
             .list("T")) {
        out.push_back(from_model(T));
    }
    return out;
}

std::vector<Taylm> Taylm::from_zonotope(const cora::sets::Zonotope &Z, int max_order) {
    std::vector<Taylm> out;
    for (const Reply &T :
         ask("taylm.fromZonotope", {{"Z", Zonotope(Z)}, {"maxOrder", int64_t(max_order)}})
             .list("T")) {
        out.push_back(from_model(T));
    }
    return out;
}

std::vector<Taylm> Taylm::from_interval(const cora::sets::Interval &I, int max_order) {
    // one model per coordinate of the reply
    std::vector<Taylm> out;
    for (const Reply &T :
         ask("taylm.fromInterval", {{"I", Interval(I)}, {"maxOrder", int64_t(max_order)}})
             .list("T")) {
        out.push_back(from_model(T));
    }
    return out;
}

PolyZonotope Taylm::poly_zonotope(const std::vector<Taylm> &T) {
    return ask("taylm.polyZonotope", {{"T", aux_wire(T)}}).get<PolyZonotope>("P");
}


// The constructors ---------------------------------------------------------------------------

Taylm taylm_constant(double c, int64_t vars, int max_order) {
    return Taylm::from_model(
        ask("taylm.constant", {{"c", c}, {"vars", vars}, {"maxOrder", int64_t(max_order)}})
            .member("T"));
}

Taylm taylm_from_range(double lo, double hi, int64_t vars, int max_order) {
    return Taylm::from_model(
        ask("taylm.fromRange",
            {{"lo", lo}, {"hi", hi}, {"vars", vars}, {"maxOrder", int64_t(max_order)}})
            .member("T"));
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
