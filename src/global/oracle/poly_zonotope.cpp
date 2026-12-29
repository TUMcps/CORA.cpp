// poly_zonotope - lean::PolyZonotope, a polynomial zonotope computed by CORALean
//
// See also: lean/request.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       13-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include "cora/global/error.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The wire form of the exponents: p rows, h columns, row by row.
Json aux_exponents_json(const cora::sets::Exponents &Exp, std::size_t p) {
    Json data = Json::array();
    for (std::size_t i = 0; i < p; ++i) {
        for (const std::vector<int> &col : Exp) {
            data.push(Json(int64_t(col[i])));
        }
    }
    return Json::object()
        .set("rows", int64_t(p))
        .set("cols", int64_t(Exp.size()))
        .set("data", data);
}

/// The exponents of the wire form, one column per generator.
cora::sets::Exponents aux_exponents_of(const Json &j) {
    const int64_t p = std::stoll(j.at("rows").text), h = std::stoll(j.at("cols").text);
    const Json &data = j.at("data");
    cora::sets::Exponents Exp(std::size_t(h), std::vector<int>(std::size_t(p), 0));
    for (int64_t i = 0; i < p; ++i) {
        for (int64_t l = 0; l < h; ++l) {
            Exp[std::size_t(l)][std::size_t(i)] =
                std::stoi(data.items[std::size_t(i * h + l)].text);
        }
    }
    return Exp;
}

/// CORA's columns of the stored rows: the center (n, 1) of c (n), the generators (n, h) of G (h,
/// n).
cora::Tensor aux_columns(const cora::Tensor &t) {
    return t.ndim() == 1 ? t.expand_dims(-1) : t.matrix_transpose();
}

/// The polynomial zonotope of the reply member `key`.
PolyZonotope aux_set(const char *op, std::initializer_list<Operand> operands) {
    return ask(op, operands).get<PolyZonotope>("P");
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Construction -------------------------------------------------------------------------------

PolyZonotope::PolyZonotope(const cora::sets::PolyZonotope &P)
    : c_(Tensor::from(aux_columns(P.center()))), G_(Tensor::from(aux_columns(P.generators()))),
      GI_(Tensor::from(aux_columns(P.independent_generators()))), E_(Interval::origin(P.dim())),
      Exp_(P.exponents()), id_(P.ids()) {}

PolyZonotope::PolyZonotope(Tensor c, Tensor G, Tensor GI, Interval E, cora::sets::Exponents Exp,
                           std::vector<int64_t> id)
    : c_(std::move(c)), G_(std::move(G)), GI_(std::move(GI)), E_(std::move(E)),
      Exp_(std::move(Exp)), id_(std::move(id)) {}

// the columns as given, so that the oracle's constructor does the merge and the order
PolyZonotope PolyZonotope::construct(const cora::Tensor &c, const cora::Tensor &G,
                                     const cora::Tensor &GI, const cora::sets::Exponents &Exp,
                                     const std::vector<int64_t> &id) {
    const PolyZonotope raw(Tensor::from(c), Tensor::from(G), Tensor::from(GI),
                           Interval::origin(c.shape()[0]), Exp, id);
    return aux_set("polyZonotope.constructor", {{"P", raw}});
}

PolyZonotope PolyZonotope::from_zonotope(const cora::sets::Zonotope &Z) {
    return aux_set("zonotope.polyZonotope", {{"Z", Zonotope(Z)}});
}

PolyZonotope PolyZonotope::from_interval(const cora::sets::Interval &I) {
    return aux_set("interval.polyZonotope", {{"I", Interval(I)}});
}


// Operations ---------------------------------------------------------------------------------

// the sums: a polynomial zonotope, a zonotope, an interval, a point
PolyZonotope PolyZonotope::plus(const PolyZonotope &Q) const {
    return aux_set("polyZonotope.plus", {{"P", *this}, {"Q", Q}});
}

PolyZonotope PolyZonotope::plus(const cora::sets::Zonotope &Z) const {
    return aux_set("polyZonotope.plus", {{"P", *this}, {"Z", Zonotope(Z)}});
}

PolyZonotope PolyZonotope::plus(const cora::sets::Interval &I) const {
    return aux_set("polyZonotope.plus", {{"P", *this}, {"I", Interval(I)}});
}

PolyZonotope PolyZonotope::plus(const cora::Tensor &v) const {
    return aux_set("polyZonotope.plus", {{"P", *this}, {"v", Tensor::from(v)}});
}

// the map, the reduction and the hull
PolyZonotope PolyZonotope::linear_map(const cora::Tensor &M) const {
    return aux_set("polyZonotope.mtimes", {{"M", Tensor::from(M)}, {"P", *this}});
}

PolyZonotope PolyZonotope::eval_powers(const cora::Tensor &coeffs) const {
    return aux_set("polyZonotope.evalPowers", {{"P", *this}, {"coeffs", Tensor::from(coeffs)}});
}

PolyZonotope PolyZonotope::reduce(int order) const {
    return aux_set("polyZonotope.reduce", {{"P", *this}, {"order", order}, {"method", "girard"}});
}

PolyZonotope PolyZonotope::enclose(const PolyZonotope &Q) const {
    return aux_set("polyZonotope.enclose", {{"P", *this}, {"Q", Q}});
}

// the center, the exact sum and the Cartesian product
Tensor PolyZonotope::center_of() const {
    return ask("polyZonotope.center", {{"P", *this}}).get<Tensor>("c");
}

PolyZonotope PolyZonotope::exact_plus(const PolyZonotope &Q) const {
    return aux_set("polyZonotope.exactPlus", {{"P", *this}, {"Q", Q}});
}

PolyZonotope PolyZonotope::cart_prod(const cora::sets::Zonotope &Z) const {
    return aux_set("polyZonotope.cartProd", {{"P", *this}, {"Z", Zonotope(Z)}});
}

PolyZonotope PolyZonotope::quad_map(const std::vector<Tensor> &Q) const {
    return aux_set("polyZonotope.quadMap", {{"P", *this}, {"Q", Q}});
}

// the two halves of the box, along the coordinate dim
std::pair<PolyZonotope, PolyZonotope> PolyZonotope::split(int64_t dim) const {
    const Reply r = ask("polyZonotope.split", {{"P", *this}, {"dim", dim}});
    return {r.get<PolyZonotope>("P1"), r.get<PolyZonotope>("P2")};
}

// the compaction and the projection
PolyZonotope PolyZonotope::compact() const {
    return aux_set("polyZonotope.compact", {{"P", *this}});
}

PolyZonotope PolyZonotope::project(const std::vector<int64_t> &dims) const {
    return aux_set("polyZonotope.project", {{"P", *this}, {"dims", dims}});
}

bool PolyZonotope::is_intersecting(const cora::sets::Polytope &S, double tol) const {
    return ask("polyZonotope.isIntersecting", {{"P", *this}, {"S", Polytope(S)}, {"tol", tol}})
        .get<bool>("value");
}

// the two halves of a split, the factor [0, 1] first
std::pair<PolyZonotope, PolyZonotope> PolyZonotope::split_dep_factor(int64_t id) const {
    const Reply r = ask("polyZonotope.splitDepFactor", {{"P", *this}, {"factor", id}});
    return {r.get<PolyZonotope>("P1"), r.get<PolyZonotope>("P2")};
}

std::pair<PolyZonotope, PolyZonotope> PolyZonotope::split_longest_gen() const {
    const Reply r = ask("polyZonotope.splitLongestGen", {{"P", *this}});
    return {r.get<PolyZonotope>("P1"), r.get<PolyZonotope>("P2")};
}


// Identifiers and structure -----------------------------------------------------------------------

// the identifiers renamed
PolyZonotope PolyZonotope::replace_id(const std::vector<int64_t> &old_ids,
                                      const std::vector<int64_t> &new_ids) const {
    return aux_set("polyZonotope.replaceId",
                   {{"P", *this}, {"idOld", old_ids}, {"idNew", new_ids}});
}

PolyZonotope PolyZonotope::replace_id(const std::vector<int64_t> &new_ids) const {
    return aux_set("polyZonotope.replaceId", {{"P", *this}, {"idNew", new_ids}});
}

// added, removed and the part of some factors
PolyZonotope PolyZonotope::restore_id(const std::vector<int64_t> &ids) const {
    return aux_set("polyZonotope.restoreId", {{"P", *this}, {"ids", ids}});
}

PolyZonotope PolyZonotope::rm_id(const std::vector<int64_t> &ids) const {
    return aux_set("polyZonotope.rmId", {{"P", *this}, {"ids", ids}});
}

std::pair<PolyZonotope, PolyZonotope> PolyZonotope::only_id(const std::vector<int64_t> &ids) const {
    const Reply r = ask("polyZonotope.onlyId", {{"P", *this}, {"ids", ids}});
    return {r.get<PolyZonotope>("P1"), r.get<PolyZonotope>("P2")};
}

PolyZonotope PolyZonotope::no_indep() const {
    return aux_set("polyZonotope.noIndep", {{"P", *this}});
}


// Values and maps ---------------------------------------------------------------------------------

// the factors at values
PolyZonotope PolyZonotope::get_subset(const std::vector<int64_t> &ids,
                                      const cora::Tensor &val) const {
    return aux_set("polyZonotope.getSubset",
                   {{"P", *this}, {"ids", ids}, {"val", Tensor::from(val)}});
}

PolyZonotope PolyZonotope::resolve(const cora::Tensor &x,
                                   const std::optional<std::vector<int64_t>> &ids) const {
    std::vector<Operand> operands = {{"P", *this}, {"x", Tensor::from(x)}};
    if (ids) {
        operands.push_back({"ids", *ids});
    }
    return ask("polyZonotope.resolve", operands).get<PolyZonotope>("P");
}

// the coordinates, the restructuring and the derivative
PolyZonotope PolyZonotope::lift(int64_t N, const std::vector<int64_t> &dims) const {
    return aux_set("polyZonotope.lift", {{"P", *this}, {"N", N}, {"dims", dims}});
}

PolyZonotope PolyZonotope::restructure() const {
    return aux_set("polyZonotope.restructure", {{"P", *this}});
}

PolyZonotope PolyZonotope::jacobian(int64_t id) const {
    return aux_set("polyZonotope.jacobian", {{"P", *this}, {"factor", id}});
}

// the sum of a list, the combinations
PolyZonotope PolyZonotope::sum(const std::vector<PolyZonotope> &list) const {
    return aux_set("polyZonotope.sum", {{"P", *this}, {"L", list}});
}

PolyZonotope PolyZonotope::linear_combination(const PolyZonotope &Q) const {
    return aux_set("polyZonotope.linComb", {{"P", *this}, {"Q", Q}});
}

PolyZonotope PolyZonotope::convex_hull(const PolyZonotope &Q) const {
    return aux_set("polyZonotope.convHull", {{"P", *this}, {"Q", Q}});
}

PolyZonotope PolyZonotope::compact_gens() const {
    return aux_set("polyZonotope.compactGens", {{"P", *this}});
}

PolyZonotope PolyZonotope::mul(const PolyZonotope &Q) const {
    return aux_set("polyZonotope.mul", {{"P", *this}, {"Q", Q}});
}

// the products, the partition and the interval
PolyZonotope PolyZonotope::matrix_map(const PolyZonotope &Q, int64_t n, int64_t k,
                                      int64_t m) const {
    return aux_set("polyZonotope.matMap", {{"P", *this}, {"Q", Q}, {"n", n}, {"k", k}, {"m", m}});
}

PolyZonotope PolyZonotope::cubic_map(const std::vector<std::vector<cora::Tensor>> &T) const {
    std::vector<std::vector<Tensor>> wire;
    for (const std::vector<cora::Tensor> &row : T) {
        wire.emplace_back();
        for (const cora::Tensor &M : row) {
            wire.back().push_back(Tensor::from(M));
        }
    }
    return aux_set("polyZonotope.cubMap", {{"P", *this}, {"T", wire}});
}

PolyZonotope PolyZonotope::part_zonotope(const std::vector<int64_t> &ids) const {
    return aux_set("polyZonotope.partZonotope", {{"P", *this}, {"ids", ids}});
}

PolyZonotope PolyZonotope::outer_approx(double tol, const std::vector<int64_t> &ids) const {
    return aux_set("polyZonotope.outerApprox", {{"P", *this}, {"tol", tol}, {"ids", ids}});
}


// Predicates --------------------------------------------------------------------------------------

// the oracle takes no tolerance, tol = 0 is its only value
bool PolyZonotope::is_bounded() const {
    return ask("polyZonotope.isBounded", {{"P", *this}}).get<bool>("value");
}

bool PolyZonotope::is_full_dim() const {
    return ask("polyZonotope.isFullDim", {{"P", *this}}).get<bool>("value");
}

bool PolyZonotope::isequal(const PolyZonotope &Q) const {
    return ask("polyZonotope.isequal", {{"P", *this}, {"Q", Q}}).get<bool>("value");
}

bool PolyZonotope::representsa_point() const {
    return ask("polyZonotope.representsa", {{"P", *this}, {"type", "point"}}).get<bool>("value");
}

// the conversions and the dimension
Zonotope PolyZonotope::zonotope() const {
    return ask("polyZonotope.zonotope", {{"P", *this}}).get<Zonotope>("Z");
}

Interval PolyZonotope::interval() const {
    return ask("polyZonotope.interval", {{"P", *this}}).get<Interval>("I");
}

int64_t PolyZonotope::dim() const {
    return ask("polyZonotope.dim", {{"P", *this}}).get<int64_t>("value");
}


// Crossing -----------------------------------------------------------------------------------

cora::sets::PolyZonotope PolyZonotope::gather() const {
    const auto [inf, sup] = E_.gather();
    const auto zero = [](const cora::Tensor &T) {
        const std::vector<double> x = T.data();
        return std::all_of(x.begin(), x.end(), [](double v) { return v == 0.0; });
    };
    if (!zero(inf) || !zero(sup)) {
        CORA_FAIL(Error::wrong_value,
                  "a polynomial zonotope with an error interval does not cross");
    }
    // the rows of CORA's columns
    return {c_.gather().squeeze(-1),
            G_.gather().matrix_transpose(),
            GI_.gather().matrix_transpose(),
            Exp_,
            id_,
            sets::detail::Verbatim{}};
}

// the wire form is {c, G, GI, Exp, E, id}
Json PolyZonotope::to_json() const {
    Json ids = Json::array();
    for (const int64_t i : id_) {
        ids.push(Json(i));
    }
    Json j = Json::object();
    j.set("c", c_.to_json())
        .set("G", G_.to_json())
        .set("GI", GI_.to_json())
        .set("Exp", aux_exponents_json(Exp_, id_.size()))
        .set("E", E_.to_json())
        .set("id", ids);
    return j;
}

PolyZonotope PolyZonotope::from_json(const std::string &dtype, const Json &j) {
    // the sparse exponents first: the number of factors is read with them
    cora::sets::Exponents Exp = aux_exponents_of(j.at("Exp"));
    // a reply without identifiers numbers the factors of the exponent matrix 1, ..., p
    std::vector<int64_t> id;
    if (j.find("id") != nullptr) {
        for (const Json &i : j.at("id").items) {
            id.push_back(std::stoll(i.text));
        }
    } else {
        for (int64_t k = 1; k <= std::stoll(j.at("Exp").at("rows").text); ++k) {
            id.push_back(k);
        }
    }
    // the set, its sparse exponents and identifiers as read
    return {Tensor::from_json(dtype, j.at("c")),
            Tensor::from_json(dtype, j.at("G")),
            Tensor::from_json(dtype, j.at("GI")),
            Interval::from_json(dtype, j.at("E")),
            std::move(Exp),
            std::move(id)};
}

bool PolyZonotope::is_its_zonotope(int64_t factors,
                                   const std::vector<std::vector<int>> &exponents) {
    std::vector<std::vector<int64_t>> columns;
    columns.reserve(exponents.size());
    for (const std::vector<int> &column : exponents) {
        columns.emplace_back(column.begin(), column.end());
    }
    return ask("polyZonotope.isItsZonotope", {{"factors", factors}, {"exponents", Wire(columns)}})
        .get<bool>("value");
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
