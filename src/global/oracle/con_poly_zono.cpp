// con_poly_zono - lean::ConPolyZono: the `conPolyZono.*` ops of the CORALean oracle
//
// The wire form is lean::PolyZonotope's {c, G, GI, Exp, E, id} with the rows {A, b, EC}: the
// polynomial part is written and read by lean::PolyZonotope, and so are the rows, as the
// polynomial zonotope of center b, generator columns A and exponents EC (A is CORA's matrix
// already). A reply carries no identifiers; gather() gives them 1..p, as CORA after an operation.
//
// Syntax:
//           lean::ConPolyZono S(cpz);
//           cora::sets::ConPolyZono r = S.intersect(S2).gather();
//
// See also: con_poly_zono.h, poly_zonotope.cpp

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   17-December-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_poly_zono.h"
#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/oracle/capsule.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/ellipsoid.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/taylm.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_level_set/poly_level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The identifiers 1..p as a JSON array.
Json aux_ids(int64_t p) {
    Json ids = Json::array();
    for (int64_t i = 1; i <= p; ++i) {
        ids.push(Json(i));
    }
    return ids;
}

/// The number of factors of a wire set: the rows of its exponents.
int64_t aux_factors(const Json &j) { return std::stoll(j.at("Exp").at("rows").text); }


} // namespace


// ===========================================  MAIN  =========================================== //

// Construction and crossing ------------------------------------------------------------------

// the polynomial part, then the rows as the polynomial zonotope of center b and columns A
ConPolyZono::ConPolyZono(const cora::sets::ConPolyZono &S)
    : dtype_(Tensor(S.c().expand_dims(-1)).dtype()), json_(PolyZonotope(S.poly_part()).to_json()) {
    const cora::sets::PolyLevelSet &C = S.constraints();
    const cora::sets::PolyZonotope rows(C.b(), C.A().matrix_transpose(),
                                        C.b().zeros_like({0, C.num_rows()}), C.exponents(), S.ids(),
                                        sets::detail::Verbatim{});
    const Json R = PolyZonotope(rows).to_json();
    json_.set("A", R.at("G")).set("b", R.at("c")).set("EC", R.at("Exp"));
}

ConPolyZono ConPolyZono::of_reply(const Reply &r, const char *key) {
    return {cora::lean::dtype(), r.get<Json>(key)};
}

cora::sets::ConPolyZono ConPolyZono::gather() const {
    const int64_t p = aux_factors(json_);
    // the polynomial part through lean::PolyZonotope, with the identifiers 1..p
    Json part = json_;
    part.set("id", aux_ids(p));
    const cora::sets::PolyZonotope P = PolyZonotope::from_json(dtype_, part).gather();
    // the rows: their slack must be zero, as the error interval
    const cora::Tensor b = Tensor::from_json(dtype_, json_.at("b")).gather().squeeze(-1);
    if (const Json *slack = json_.find("b_error")) {
        for (const double v : Tensor::from_json(dtype_, *slack).gather().data()) {
            if (v != 0.0) {
                CORA_FAIL(Error::wrong_value, "a constraint row with a slack does not cross");
            }
        }
    }
    // the exponents EC through the same reader, a set of center b and columns A
    Json rows = Json::object();
    rows.set("c", json_.at("b")).set("G", json_.at("A")).set("Exp", json_.at("EC"));
    rows.set("GI", Tensor(b.zeros_like({0, b.shape()[0]})).to_json()).set("id", aux_ids(p));
    rows.set("E", Interval(cora::sets::Interval(b.zeros_like(), b.zeros_like())).to_json());
    const cora::sets::PolyZonotope R = PolyZonotope::from_json(dtype_, rows).gather();
    return {P, cora::sets::PolyLevelSet(R.generators().matrix_transpose(), b, R.exponents(), p)};
}


// The conversions and constructors -----------------------------------------------------------

ConPolyZono ConPolyZono::from_zonotope(const cora::sets::Zonotope &Z) {
    return of_reply(ask("conPolyZono.ofZonotope", {{"Z", Zonotope(Z)}}), "cPZ");
}

ConPolyZono ConPolyZono::from_poly_zonotope(const cora::sets::PolyZonotope &P) {
    return of_reply(ask("conPolyZono.ofPolyZonotope", {{"P", PolyZonotope(P)}}));
}

ConPolyZono ConPolyZono::from_con_zonotope(const cora::sets::ConZonotope &cz) {
    return of_reply(ask("conPolyZono.ofConZonotope", {{"cZ", ConZonotope(cz)}}));
}

ConPolyZono ConPolyZono::from_polytope(const cora::sets::Polytope &P,
                                       const cora::sets::Interval &box) {
    return of_reply(ask("polytope.conPolyZono", {{"P", Polytope(P)}, {"B", Interval(box)}}), "cPZ");
}

// a capsule, the queries and the differences ------------------------------------------------

ConPolyZono ConPolyZono::from_capsule(const cora::sets::Capsule &C) {
    return of_reply(ask("capsule.conPolyZono", {{"C", Capsule(C)}}), "cPZ");
}

bool ConPolyZono::is_intersecting(const cora::sets::Polytope &P) const {
    return ask("conPolyZono.isIntersecting", {{"cPZ", *this}, {"P", Polytope(P)}})
        .get<bool>("value");
}

bool ConPolyZono::is_intersecting(const cora::sets::Interval &I) const {
    return ask("conPolyZono.isIntersecting", {{"cPZ", *this}, {"I", Interval(I)}})
        .get<bool>("value");
}

// the other partners ----------------------------------------------------------------------

bool ConPolyZono::is_intersecting(const cora::sets::Zonotope &S) const {
    return ask("conPolyZono.isIntersecting", {{"cPZ", *this}, {"Z", Zonotope(S)}})
        .get<bool>("value");
}

bool ConPolyZono::is_intersecting(const cora::sets::ConZonotope &S) const {
    return ask("conPolyZono.isIntersecting", {{"cPZ", *this}, {"cZ", ConZonotope(S)}})
        .get<bool>("value");
}

bool ConPolyZono::is_intersecting(const cora::sets::ZonoBundle &bundle) const {
    return ask("conPolyZono.isIntersecting", {{"cPZ", *this}, {"zB", ZonoBundle(bundle)}})
        .get<bool>("value");
}

// a partner with factors of its own enters by the zonotope of its polynomial part
bool ConPolyZono::is_intersecting(const cora::sets::PolyZonotope &poly) const {
    return ask("conPolyZono.isIntersecting", {{"cPZ", *this}, {"pZ", PolyZonotope(poly)}})
        .get<bool>("value");
}

bool ConPolyZono::is_intersecting(const cora::sets::ConPolyZono &other) const {
    return ask("conPolyZono.isIntersecting", {{"cPZ", *this}, {"cPZ2", ConPolyZono(other)}})
        .get<bool>("value");
}

bool ConPolyZono::is_intersecting(const cora::sets::Capsule &S) const {
    return ask("conPolyZono.isIntersecting", {{"cPZ", *this}, {"C", Capsule(S)}})
        .get<bool>("value");
}

ConPolyZono ConPolyZono::mink_diff(const cora::sets::Zonotope &Z) const {
    return of_reply(ask("conPolyZono.minkDiff", {{"cPZ", *this}, {"Z", Zonotope(Z)}}), "cPZ");
}

ConPolyZono ConPolyZono::mink_diff_v(const Tensor &V) const {
    return of_reply(ask("conPolyZono.minkDiffV", {{"cPZ", *this}, {"V", V}}), "cPZ");
}

ConPolyZono ConPolyZono::from_taylm(const std::vector<Taylm> &T) {
    Json list = Json::array();
    for (const Taylm &t : T) {
        list.push(t.to_json());
    }
    return of_reply(ask("taylm.conPolyZono", {{"T", Wire(std::move(list), cora::lean::dtype())}}));
}

ConPolyZono ConPolyZono::from_ellipsoid(const cora::sets::Ellipsoid &E) {
    // 1. the decomposition Q = U diag(s) U' of CORA.cpp's backend
    const std::array<cora::Tensor, 3> usv = E.Q().svd();
    // 2. the oracle's set from it
    return of_reply(ask("ellipsoid.conPolyZono",
                        {{"E", Ellipsoid(E)}, {"U", Tensor(usv[0])}, {"s", Tensor(usv[1])}}));
}

ConPolyZono ConPolyZono::origin(int64_t n) {
    return of_reply(ask("conPolyZono.origin", {{"n", n}}));
}

ConPolyZono ConPolyZono::empty(int64_t n) { return of_reply(ask("conPolyZono.empty", {{"n", n}})); }


// Operations ---------------------------------------------------------------------------------

ConPolyZono ConPolyZono::linear_map(const Tensor &M) const {
    return of_reply(ask("conPolyZono.mtimes", {{"cPZ", Wire(json_, dtype_)}, {"M", M}}));
}

// the binary ops of two sets, each as the op of the oracle
ConPolyZono ConPolyZono::plus(const ConPolyZono &S) const {
    return of_reply(
        ask("conPolyZono.plus", {{"cPZ", Wire(json_, dtype_)}, {"cPZ2", Wire(S.json_, dtype_)}}));
}

// the sum over shared factors, and the products
ConPolyZono ConPolyZono::exact_plus(const ConPolyZono &S) const {
    return of_reply(ask("conPolyZono.exactPlus",
                        {{"cPZ", Wire(json_, dtype_)}, {"cPZ2", Wire(S.json_, dtype_)}}));
}

ConPolyZono ConPolyZono::cart_prod(const ConPolyZono &S) const {
    return of_reply(ask("conPolyZono.cartProd",
                        {{"cPZ", Wire(json_, dtype_)}, {"cPZ2", Wire(S.json_, dtype_)}}));
}

ConPolyZono ConPolyZono::intersect(const ConPolyZono &S) const {
    return of_reply(
        ask("conPolyZono.and", {{"cPZ", Wire(json_, dtype_)}, {"cPZ2", Wire(S.json_, dtype_)}}));
}

ConPolyZono ConPolyZono::linear_combination(const ConPolyZono &S) const {
    return of_reply(ask("conPolyZono.linComb",
                        {{"cPZ", Wire(json_, dtype_)}, {"cPZ2", Wire(S.json_, dtype_)}}));
}

ConPolyZono ConPolyZono::convex_hull(const ConPolyZono &S) const {
    return of_reply(ask("conPolyZono.convHull",
                        {{"cPZ", Wire(json_, dtype_)}, {"cPZ2", Wire(S.json_, dtype_)}}));
}

// the coordinates, the reductions and the splits
ConPolyZono ConPolyZono::project(const std::vector<int64_t> &dims) const {
    return of_reply(ask("conPolyZono.project", {{"cPZ", Wire(json_, dtype_)}, {"dims", dims}}));
}

ConPolyZono ConPolyZono::lift(int64_t N, const std::vector<int64_t> &dims) const {
    return of_reply(
        ask("conPolyZono.lift", {{"cPZ", Wire(json_, dtype_)}, {"N", N}, {"dims", dims}}));
}

// the reductions
ConPolyZono ConPolyZono::compact() const {
    return of_reply(ask("conPolyZono.compact", {{"cPZ", Wire(json_, dtype_)}}));
}

ConPolyZono ConPolyZono::reduce(int order) const {
    return of_reply(ask("conPolyZono.reduce",
                        {{"cPZ", Wire(json_, dtype_)}, {"order", order}, {"method", "girard"}}));
}

// the quadratic forms, and the rescaling on the contracted domain
ConPolyZono ConPolyZono::quad_map(const std::vector<Tensor> &Q) const {
    return of_reply(ask("conPolyZono.quadMap", {{"cPZ", Wire(json_, dtype_)}, {"Q", Q}}));
}

ConPolyZono ConPolyZono::rescale(const std::optional<Interval> &D) const {
    if (!D) {
        return of_reply(ask("conPolyZono.rescale", {{"cPZ", Wire(json_, dtype_)}}));
    }
    return of_reply(ask("conPolyZono.rescale", {{"cPZ", Wire(json_, dtype_)}, {"D", *D}}));
}

std::pair<ConPolyZono, ConPolyZono> ConPolyZono::split(int64_t dim, const Interval &I) const {
    const Reply r =
        ask("conPolyZono.split", {{"cPZ", Wire(json_, dtype_)}, {"dim", dim}, {"I", I}});
    return {of_reply(r, "cPZ1"), of_reply(r, "cPZ2")};
}

ConPolyZono ConPolyZono::get_subset(int64_t id, double cen, double rad) const {
    return of_reply(
        ask("conPolyZono.getSubset", {{"cPZ", Wire(json_, dtype_)},
                                      {"factor", id},
                                      {"cen", Wire(Json(Tensor::encode(cen)), dtype_)},
                                      {"rad", Wire(Json(Tensor::encode(rad)), dtype_)}}));
}

// the halves along a factor
std::pair<ConPolyZono, ConPolyZono> ConPolyZono::split_dep_factor(int64_t id) const {
    const Reply r =
        ask("conPolyZono.splitDepFactor", {{"cPZ", Wire(json_, dtype_)}, {"factor", id}});
    return {of_reply(r, "cPZ1"), of_reply(r, "cPZ2")};
}

std::pair<ConPolyZono, ConPolyZono> ConPolyZono::split_longest_gen() const {
    const Reply r = ask("conPolyZono.splitLongestGen", {{"cPZ", Wire(json_, dtype_)}});
    return {of_reply(r, "cPZ1"), of_reply(r, "cPZ2")};
}


// The queries --------------------------------------------------------------------------------

int64_t ConPolyZono::dim() const {
    return ask("conPolyZono.dim", {{"cPZ", Wire(json_, dtype_)}}).get<int64_t>("value");
}

Tensor ConPolyZono::center() const {
    return ask("conPolyZono.center", {{"cPZ", Wire(json_, dtype_)}}).get<Tensor>("c");
}

Interval ConPolyZono::interval() const {
    return ask("conPolyZono.interval", {{"cPZ", Wire(json_, dtype_)}}).get<Interval>("I");
}

Zonotope ConPolyZono::zonotope() const {
    return ask("conPolyZono.zonotope", {{"cPZ", Wire(json_, dtype_)}}).get<Zonotope>("Z");
}

// the polynomial part, with the identifiers 1..p it lacks
PolyZonotope ConPolyZono::poly_zonotope() const {
    Json P = ask("conPolyZono.polyZonotope", {{"cPZ", Wire(json_, dtype_)}}).get<Json>("P");
    P.set("id", aux_ids(aux_factors(P)));
    return PolyZonotope::from_json(dtype_, P);
}

bool ConPolyZono::isequal(const ConPolyZono &S) const {
    return ask("conPolyZono.isequal",
               {{"cPZ", Wire(json_, dtype_)}, {"cPZ2", Wire(S.json_, dtype_)}})
        .get<bool>("value");
}

bool ConPolyZono::representsa_point() const {
    return ask("conPolyZono.representsa", {{"cPZ", Wire(json_, dtype_)}, {"type", "point"}})
        .get<bool>("value");
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
