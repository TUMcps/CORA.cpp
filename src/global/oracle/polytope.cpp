// polytope - lean::Polytope, a polytope of exact values in either form, computed by CORALean
//
// See also: lean/con_zonotope.h, lean/request.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   21-November-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope.h"
#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"

#include "cora/global/oracle/request.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The polytope `P` of the response to `op` on the operands.
Polytope aux_set(const Reply &reply) { return reply.get<Polytope>("P"); }

// The member `key` of the wire form as a tensor of the dtype, back in doubles.
cora::Tensor aux_part(const std::string &dtype, const Json &j, const char *key) {
    return Tensor::from_json(dtype, j.at(key)).gather();
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Construction and crossing ------------------------------------------------------------------

// the wire form {A, b, Ae, be} or {V} is CORA's: the offsets (m, 1) and the vertices (n, p)
Polytope::Polytope(const cora::sets::Polytope &P) : dtype_(), json_(Json::object()) {
    if (P.is_h_rep()) {
        dtype_ = Tensor(P.A()).dtype();
        json_.set("A", Tensor(P.A()).to_json()).set("b", Tensor(P.b()).to_json());
        json_.set("Ae", Tensor(P.Ae()).to_json()).set("be", Tensor(P.be()).to_json());
    } else {
        dtype_ = Tensor(P.V()).dtype();
        json_.set("V", Tensor(P.V().matrix_transpose()).to_json());
    }
}

bool Polytope::exact() const {
    for (const char *key : {"E", "b_error", "be_error"}) {
        if (const Json *error = json_.find(key)) {
            if (!zero_valued(*error)) {
                return false;
            }
        }
    }
    return true;
}

CORA_FROM_NUMBERS cora::sets::Polytope Polytope::nominal() const {
    // back to one vertex per row and to the offset vectors (m)
    if (vertices()) {
        return cora::sets::Polytope(aux_part(dtype_, json_, "V").matrix_transpose());
    }
    const auto offsets = [&](const char *key) {
        const cora::Tensor b = aux_part(dtype_, json_, key);
        return b.reshape({b.numel()});
    };
    // the equalities are optional in a response of the oracle
    const int64_t n = Tensor::from_json(dtype_, json_.at("A")).cols();
    const cora::Tensor Ae = json_.find("Ae") ? aux_part(dtype_, json_, "Ae")
                                             : cora::Tensor::zeros({0, n}),
                       be = json_.find("be") ? offsets("be") : cora::Tensor::zeros({0});
    return {aux_part(dtype_, json_, "A"), offsets("b"), Ae, be};
}

cora::sets::Polytope Polytope::gather() const {
    if (!exact()) {
        CORA_FAIL(Error::wrong_value, "the oracle's polytope has a nonempty error interval");
    }
    return nominal();
}


// Operations ---------------------------------------------------------------------------------

Polytope Polytope::inf(int64_t n) { return aux_set(ask("polytope.Inf", {{"n", n}})); }

Polytope Polytope::empty(int64_t n) { return aux_set(ask("polytope.empty", {{"n", n}})); }

Polytope Polytope::intersect(const Polytope &P2) const {
    return aux_set(ask("polytope.and", {{"P", *this}, {"P2", P2}}));
}

Polytope Polytope::complement(double eps) const {
    return aux_set(ask("polytope.not", {{"P", *this}, {"eps", eps}}));
}

Polytope Polytope::normalize_constraints_cora(const Interval &dom) const {
    return aux_set(
        ask("polytope.normalizeConstraintsCora", {{"P", *this}, {"dom", dom}, {"type", "b"}}));
}

Polytope Polytope::reduce_over_domain(const Interval &dom, const std::string &type) const {
    // p: the Newton steps of a row's length where the scalar has no square root of its own
    return aux_set(
        ask("polytope.reduceOverDomain", {{"P", *this}, {"dom", dom}, {"p", 20}, {"type", type}}));
}

Polytope Polytope::mink_diff_cora(const Interval &I) const {
    return aux_set(ask("polytope.minkDiffCora", {{"P", *this}, {"I", I}}));
}

Polytope Polytope::cart_prod(const Polytope &P2) const {
    return aux_set(ask("polytope.cartProd", {{"P", *this}, {"P2", P2}}));
}

// a test of containment answers a Boolean `contains`

bool Polytope::contains(const Interval &I, double tol) const {
    return ask("polytope.contains", {{"P", *this}, {"I", I}, {"tol", number(tol)}})
        .get<bool>("contains");
}

bool Polytope::contains(const Zonotope &Z, double tol) const {
    return ask("polytope.contains", {{"P", *this}, {"Z", Z}, {"tol", number(tol)}})
        .get<bool>("contains");
}

bool Polytope::contains_point(const Tensor &x) const {
    return ask("polytope.containsPoint", {{"P", *this}, {"point", x}}).get<bool>("contains");
}

Interval Polytope::interval() const {
    return ask("polytope.interval", {{"P", *this}}).get<Interval>("I");
}

Interval Polytope::center() const {
    return ask("polytope.center", {{"P", *this}}).get<Interval>("I");
}

// the vertex form: the interval and the mean, the hull, the conversion and the cloud

Polytope Polytope::convex_hull(const Polytope &P2) const {
    return aux_set(ask("polytope.convHull", {{"P", *this}, {"P2", P2}}));
}

ConZonotope Polytope::con_zonotope() const {
    return ask("polytope.conZonotope", {{"P", *this}}).get<ConZonotope>("cZ");
}

Polytope Polytope::enclose_points(const Tensor &points) {
    return aux_set(ask("polytope.enclosePoints", {{"points", points}, {"method", "outer"}}));
}

// The second batch: queries, maps of both forms and the conversions --------------------------

// the Booleans first, then the maps, each one request

Polytope Polytope::origin(int64_t n) { return aux_set(ask("polytope.origin", {{"n", n}})); }

Polytope Polytope::stack_rows(const Polytope &P2) const {
    return aux_set(ask("polytope.stackRows", {{"P", *this}, {"P2", P2}}));
}

Polytope Polytope::rescale_cols(const cora::Tensor &c, const cora::Tensor &r) const {
    return aux_set(ask("polytope.rescaleCols", {{"P", *this}, {"c", Tensor(c)}, {"r", Tensor(r)}}));
}

Polytope Polytope::select_cols(const std::vector<int64_t> &cols) const {
    Json c = Json::array();
    for (const int64_t j : cols) {
        c.push(j);
    }
    return aux_set(ask("polytope.selectCols", {{"P", *this}, {"cols", Wire(c, "")}}));
}

Polytope Polytope::select_rows(const std::vector<int64_t> &rows,
                               const std::vector<int64_t> &eq_rows) const {
    // the positions as lists of numbers
    Json r = Json::array(), e = Json::array();
    for (const int64_t i : rows) {
        r.push(i);
    }
    for (const int64_t i : eq_rows) {
        e.push(i);
    }
    return aux_set(
        ask("polytope.selectRows", {{"P", *this}, {"rows", Wire(r, "")}, {"eqRows", Wire(e, "")}}));
}

bool Polytope::is_bounded() const {
    return ask("polytope.isBounded", {{"P", *this}}).get<bool>("value");
}

bool Polytope::is_full_dim() const {
    return ask("polytope.isFullDim", {{"P", *this}}).get<bool>("value");
}

bool Polytope::isequal(const Polytope &P2) const {
    return ask("polytope.isequal", {{"P", *this}, {"P2", P2}}).get<bool>("value");
}

bool Polytope::represents_fullspace() const {
    return ask("polytope.representsa", {{"P", *this}, {"type", "fullspace"}}).get<bool>("value");
}

// disjointness: a proof when true

Certified Polytope::is_disjoint(const Interval &I) const {
    return ask("polytope.isIntersecting", {{"P", *this}, {"I", I}}).proved_disjoint();
}

Certified Polytope::is_disjoint(const Zonotope &Z) const {
    return ask("polytope.isIntersecting", {{"P", *this}, {"Z", Z}}).proved_disjoint();
}

Certified Polytope::is_disjoint(const Polytope &P2) const {
    return ask("polytope.isIntersecting", {{"P", *this}, {"P2", P2}}).proved_disjoint();
}

// the maps of the halfspace form

Polytope Polytope::minus(const Tensor &v) const {
    return aux_set(ask("polytope.minus", {{"P", *this}, {"v", v}}));
}

Polytope Polytope::lift(int64_t N, const std::vector<int64_t> &dims) const {
    return aux_set(ask("polytope.lift", {{"P", *this}, {"N", N}, {"dims", dims}}));
}

Polytope Polytope::project_high_dim(int64_t N, const std::vector<int64_t> &dims) const {
    return aux_set(ask("polytope.projectHighDim", {{"P", *this}, {"N", N}, {"dims", dims}}));
}

// the maps of the vertex form

Polytope Polytope::linear_map(const Tensor &M) const {
    return aux_set(ask("polytope.mtimes", {{"P", *this}, {"M", M}}));
}

Polytope Polytope::plus(const Polytope &P2) const {
    return aux_set(ask("polytope.plus", {{"P", *this}, {"P2", P2}}));
}

Polytope Polytope::unite(const Polytope &P2) const {
    return aux_set(ask("polytope.or", {{"P", *this}, {"P2", P2}}));
}

Polytope Polytope::project(const std::vector<int64_t> &dims) const {
    return aux_set(ask("polytope.project", {{"P", *this}, {"dims", dims}}));
}

double Polytope::support_function(const Tensor &dir) const {
    return ask("polytope.supportFunc", {{"P", *this}, {"dir", dir}}).get<double>("value");
}


// Conversions -------------------------------------------------------------------------------------

Polytope Polytope::from_interval(const Interval &I) {
    return aux_set(ask("interval.polytope", {{"I", I}}));
}

Polytope Polytope::from_empty_set(int64_t n) {
    return aux_set(ask("emptySet.polytope", {{"n", n}}));
}

Polytope Polytope::from_fullspace(int64_t n) {
    return aux_set(ask("fullspace.polytope", {{"n", n}}));
}

Polytope Polytope::from_zonotope(const Zonotope &Z, int p) {
    return aux_set(ask("zonotope.polytope", {{"Z", Z}, {"p", int64_t(p)}}));
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
