// zono_bundle - lean::ZonoBundle, a zonotope bundle of exact values, computed by CORALean
//
// See also: lean/zonotope.h, lean/request.h

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   21-November-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/json.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

#include "cora/global/oracle/request.h"

#include <cstdint>
#include <initializer_list>
#include <utility>
#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The bundle `bundle` of the response to `op` on the operands.
ZonoBundle aux_set(const char *op, std::initializer_list<Operand> operands) {
    return ask(op, operands).get<ZonoBundle>("zB");
}

std::vector<Zonotope> aux_members(const cora::sets::ZonoBundle &bundle) {
    std::vector<Zonotope> members;
    for (const cora::sets::Zonotope &Z : bundle.zonotopes()) {
        members.emplace_back(Z);
    }
    return members;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Construction and crossing ------------------------------------------------------------------

ZonoBundle::ZonoBundle(const cora::sets::ZonoBundle &bundle) : Z_(aux_members(bundle)) {}

ZonoBundle::ZonoBundle(std::vector<Zonotope> zonotopes) : Z_(std::move(zonotopes)) {}

cora::sets::ZonoBundle ZonoBundle::nominal() const {
    std::vector<cora::sets::Zonotope> members;
    members.reserve(Z_.size());
    for (const Zonotope &Z : Z_) {
        members.push_back(Z.gather().first);
    }
    return cora::sets::ZonoBundle(std::move(members));
}

// the wire form is {"Zs": [zonotope, ...]}

Json ZonoBundle::to_json() const {
    Json list = Json::array();
    for (const Zonotope &Z : Z_) {
        list.push(Z.to_json());
    }
    return Json::object().set("Zs", list);
}

ZonoBundle ZonoBundle::from_json(const std::string &dtype, const Json &j) {
    std::vector<Zonotope> members;
    for (const Json &z : j.at("Zs").items) {
        members.push_back(Zonotope::from_json(dtype, z));
    }
    return ZonoBundle(std::move(members));
}


// Operations ---------------------------------------------------------------------------------

ZonoBundle ZonoBundle::intersect(const ZonoBundle &other) const {
    return aux_set("zonoBundle.and", {{"zB", *this}, {"zB2", other}});
}

ZonoBundle ZonoBundle::cart_prod(const ZonoBundle &other) const {
    return aux_set("zonoBundle.cartProd", {{"zB", *this}, {"zB2", other}});
}

ZonoBundle ZonoBundle::enclose(const Tensor &M, const ZonoBundle &other) const {
    return aux_set("zonoBundle.enclose", {{"zB", *this}, {"M", M}, {"zB2", other}});
}

std::pair<ZonoBundle, ZonoBundle> ZonoBundle::split(const Tensor &Lambda, const Interval &B,
                                                    int64_t j) const {
    const Reply reply =
        ask("zonoBundle.split", {{"zB", *this}, {"Lambda", Lambda}, {"B", B}, {"dim", j}});
    return {reply.get<ZonoBundle>("zB1"), reply.get<ZonoBundle>("zB2")};
}

Zonotope ZonoBundle::reduce_combined() const {
    return ask("zonoBundle.reduceCombined", {{"zB", *this}, {"method", "methC"}})
        .get<Zonotope>("Z");
}

ZonoBundle ZonoBundle::shrink() const { return aux_set("zonoBundle.shrink", {{"zB", *this}}); }

// the oracle scales every member about its own center, and lifts it by a permutation
ZonoBundle ZonoBundle::enlarge(const Tensor &factor) const {
    return aux_set("zonoBundle.enlarge", {{"zB", *this}, {"factor", factor}});
}

// the maps of CORA.cpp that the oracle computes member by member
ZonoBundle ZonoBundle::linear_map(const Tensor &M) const {
    return aux_set("zonoBundle.mtimes", {{"zB", *this}, {"M", M}});
}

ZonoBundle ZonoBundle::plus(const ZonoBundle &other) const {
    return aux_set("zonoBundle.plus", {{"zB", *this}, {"zB2", other}});
}

ZonoBundle ZonoBundle::project(const std::vector<int64_t> &dims) const {
    return aux_set("zonoBundle.project", {{"zB", *this}, {"dims", dims}});
}

ZonoBundle ZonoBundle::enclose_cora(const ZonoBundle &other) const {
    return aux_set("zonoBundle.encloseCora", {{"zB", *this}, {"zB2", other}});
}

ZonoBundle ZonoBundle::quad_map_cora(const std::vector<Tensor> &Q) const {
    return aux_set("zonoBundle.quadMapCora", {{"zB", *this}, {"Q", Q}});
}

// the quadratic map takes the list of matrices, the reduction the order
ZonoBundle ZonoBundle::quad_map(const std::vector<Tensor> &Q) const {
    return aux_set("zonoBundle.quadMap", {{"zB", *this}, {"Q", Q}});
}

ZonoBundle ZonoBundle::reduce(int order) const {
    return aux_set("zonoBundle.reduce", {{"zB", *this}, {"order", order}, {"method", "girard"}});
}

ZonoBundle ZonoBundle::replace(int64_t index, const Zonotope &Z) const {
    return aux_set("zonoBundle.replace", {{"zB", *this}, {"index", index}, {"Z", Z}});
}

ZonoBundle ZonoBundle::origin(int64_t n) { return aux_set("zonoBundle.origin", {{"n", n}}); }

// the member of least volume, and a bound of the support function
Zonotope ZonoBundle::zonotope() const {
    return ask("zonoBundle.zonotope", {{"zB", *this}}).get<Zonotope>("Z");
}

double ZonoBundle::support_function(const Tensor &dir) const {
    return ask("zonoBundle.supportFunc", {{"zB", *this}, {"dir", dir}, {"type", "upper"}})
        .get<double>("value");
}

ZonoBundle ZonoBundle::lift(int64_t N, const std::vector<int64_t> &dims) const {
    return aux_set("zonoBundle.lift", {{"zB", *this}, {"N", N}, {"dims", dims}});
}

ZonoBundle ZonoBundle::empty(int64_t n) { return aux_set("zonoBundle.empty", {{"n", n}}); }

// the bundle of one member from a zonotope or an interval
ZonoBundle ZonoBundle::from_zonotope(const Zonotope &Z) {
    return aux_set("zonotope.zonoBundle", {{"Z", Z}});
}

ZonoBundle ZonoBundle::from_interval(const Interval &I) {
    return aux_set("interval.zonoBundle", {{"I", I}});
}

ConZonotope ZonoBundle::con_zonotope() const {
    return ask("zonoBundle.conZonotope", {{"zB", *this}}).get<ConZonotope>("cZ");
}

Interval ZonoBundle::interval() const {
    return ask("zonoBundle.interval", {{"zB", *this}}).get<Interval>("I");
}

// the constant true, as a Boolean `value`
bool ZonoBundle::is_bounded() const {
    return ask("zonoBundle.isBounded", {{"zB", *this}}).get<bool>("value");
}

// a disjoint interval pair is a proof; the rest is not
Certified ZonoBundle::is_intersecting(const ZonoBundle &other, double tol) const {
    return ask("zonoBundle.isIntersecting", {{"zB", *this}, {"zB2", other}, {"tol", number(tol)}})
        .proved_disjoint();
}

// the program of a common point proved empty, or nothing
Certified ZonoBundle::is_intersecting_exact(const ZonoBundle &other, double tol) const {
    return ask("zonoBundle.isIntersectingExact",
               {{"zB", *this}, {"zB2", other}, {"tol", number(tol)}})
        .proved_disjoint();
}

bool ZonoBundle::isequal(const ZonoBundle &other, double tol) const {
    return ask("zonoBundle.isequal", {{"zB", *this}, {"zB2", other}, {"tol", number(tol)}})
        .get<bool>("value");
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
