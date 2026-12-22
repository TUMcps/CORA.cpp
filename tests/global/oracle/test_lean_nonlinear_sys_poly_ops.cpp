// test_lean_nonlinear_sys_poly_ops - the polynomial zonotope operations of poly-adaptive
//
// Every operation of priv_poly_ops against CORALean's NonlinearSys.polyOpsAdaptiveFloat (op
// nonlinearSys.polyOps), bit for bit at nearest on the lean backend: the adaptive reduction at
// several shares, the reduction of the dependent generators, the sums with a polynomial zonotope
// and with a zonotope, the exact sum, the hull, the map by an interval matrix, the restructuring,
// the absorption of the independent generators, the radius and the volume ratio. The sets are
// random, some stored verbatim with equal exponent columns, constant and zero generators, and
// some without dependent or independent generators. The mirror has no soundness theorem, so it
// certifies no row: test_lean_nonlinear_sys_poly_adaptive does that on the proven reach.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@polyZonotope/private/priv_reduceAdaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_poly_adaptive.h"
#include "oracle_testing.h"
#include "poly_zonotope_oracle_testing.h"
#include "testing.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using cora::Json;
using cora::Tensor;
using cora::sets::Exponents;
using cora::sets::Interval;
using cora::sets::PolyZonotope;
using cora::sets::Zonotope;
namespace oracle = test::oracle;
namespace dyn = cora::dynamics;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A scalar for the wire: NaN is null, the infinities "inf" and "-inf".
Json aux_scalar(double x) {
    if (std::isnan(x)) {
        return Json();
    }
    if (std::isinf(x)) {
        return Json(x > 0 ? "inf" : "-inf");
    }
    return Json(cora::lean::Tensor::encode(x));
}

/// A list of scalars for the wire.
Json aux_scalars(const std::vector<double> &v) {
    Json out = Json::array();
    for (double x : v) {
        out.push(aux_scalar(x));
    }
    return out;
}

/// The rows of a matrix (r, c) for the wire.
Json aux_rows(const Tensor &M, int64_t cols) {
    const std::vector<int64_t> s = M.shape();
    return Json::object()
        .set("rows", s.empty() ? int64_t(0) : s[0])
        .set("cols", cols)
        .set("data", aux_scalars(M.data()));
}

/// A set for the wire.
Json aux_set(const PolyZonotope &Z) {
    Json E = Json::array();
    for (const std::vector<int> &col : Z.exponents()) {
        Json c = Json::array();
        for (int e : col) {
            c.push(Json(e));
        }
        E.push(std::move(c));
    }
    Json id = Json::array();
    for (int64_t v : Z.ids()) {
        id.push(Json(v));
    }
    return Json::object()
        .set("c", aux_scalars(Z.center().data()))
        .set("G", aux_rows(Z.generators(), Z.dim()))
        .set("GI", aux_rows(Z.independent_generators(), Z.dim()))
        .set("E", std::move(E))
        .set("id", std::move(id));
}

/// Whether a list of the wire is v, bit for bit up to the sign of zero, NaN equal to NaN.
bool aux_same(const Json &j, const std::vector<double> &v) {
    if (j.size() != v.size()) {
        return false;
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        const double a = j[i].is_null() ? std::numeric_limits<double>::quiet_NaN()
                                        : cora::lean::Tensor::decode(j[i].text);
        if (!((std::isnan(a) && std::isnan(v[i])) || a == v[i])) {
            return false;
        }
    }
    return true;
}

/// Whether a set of the wire is Z: the center, the generators, the exponents and the identifiers.
bool aux_same(const Json &j, const PolyZonotope &Z) {
    const Json &E = j.at("E");
    bool exps = E.size() == Z.exponents().size();
    for (std::size_t l = 0; exps && l < E.size(); ++l) {
        const std::vector<int> &col = Z.exponents()[l];
        exps = E[l].size() == col.size();
        for (std::size_t k = 0; exps && k < col.size(); ++k) {
            exps = E[l][k].text == std::to_string(col[k]);
        }
    }
    bool ids = j.at("id").size() == Z.ids().size();
    for (std::size_t k = 0; ids && k < Z.ids().size(); ++k) {
        ids = j.at("id")[k].text == std::to_string(Z.ids()[k]);
    }
    const Json &G = j.at("G"), &GI = j.at("GI");
    return exps && ids && aux_same(j.at("c"), Z.center().data()) &&
           G.at("rows").text == std::to_string(Z.num_dependent()) &&
           aux_same(G.at("data"), Z.generators().data()) &&
           GI.at("rows").text == std::to_string(Z.independent_generators().shape()[0]) &&
           aux_same(GI.at("data"), Z.independent_generators().data());
}

/// The oracle's reply to the operation fn on the set P and the other fields.
Json aux_call(const std::string &fn, const PolyZonotope &P, Json fields) {
    fields.set("op", "nonlinearSys.polyOps")
        .set("dtype", cora::lean::dtype())
        .set("fn", fn)
        .set("P", aux_set(P));
    return cora::lean::call(fields);
}

/// A set result against the oracle's.
void aux_check_set(const std::string &what, const PolyZonotope &R, const Json &reply) {
    test::check(aux_same(reply.at("P"), R), what);
}

/// A random set stored verbatim: h dependent generators over p factors (exponents 0 .. 2, so some
/// columns are equal or constant), q independent ones, every fifth dependent generator zero.
PolyZonotope aux_verbatim(oracle::Random &rnd, int64_t n, int64_t h, int64_t p, int64_t q) {
    Exponents E;
    for (int64_t l = 0; l < h; ++l) {
        std::vector<int> col(std::size_t(p), 0);
        for (int &e : col) {
            e = static_cast<int>(rnd.uniform(0, 2.999));
        }
        E.push_back(col);
    }
    Tensor G = h == 0 ? Tensor::zeros({0, n}) : rnd.matrix(h, n);
    if (h > 0) {
        std::vector<double> g = G.data();
        for (int64_t l = 0; l < h; l += 5) {
            for (int64_t i = 0; i < n; ++i) {
                g[std::size_t(l * n + i)] = 0.0;
            }
        }
        G = Tensor::from_data(g, {h, n});
    }
    const Tensor GI = q == 0 ? Tensor::zeros({0, n}) : rnd.matrix(q, n);
    return {rnd.vector(n).squeeze(-1),     G, GI, E, oracle::poly_ids(p),
            cora::sets::detail::Verbatim{}};
}

/// A random set through the constructor.
PolyZonotope aux_random(oracle::Random &rnd, int64_t n, int64_t h, int64_t p, int64_t q) {
    return oracle::poly_of(oracle::poly_columns(rnd, {n, h, p, q}));
}

/// Every operation on the set Z, the second set Q of the same dimension.
void aux_all(const std::string &what, oracle::Random &rnd, const PolyZonotope &Z,
             const PolyZonotope &Q) {
    const int64_t n = Z.dim();
    // the adaptive reduction at several shares
    for (double d : {0.0, 0.01, 0.1, 0.5, 2.0}) {
        aux_check_set(
            what + ": reduceAdaptive " + std::to_string(d), dyn::priv_reduce_adaptive_poly(Z, d),
            aux_call("reduceAdaptive", Z, Json::object().set("diagpercent", aux_scalar(d))));
    }
    // the reduction of the dependent generators
    for (int order : {1, 2, 5}) {
        aux_check_set(what + ": reduceOnlyDep " + std::to_string(order),
                      dyn::priv_reduce_only_dep(Z, order),
                      aux_call("reduceOnlyDep", Z, Json::object().set("order", order)));
    }
    // the sums and the hull
    aux_check_set(what + ": plus", dyn::priv_poly_plus(Z, Q),
                  aux_call("plus", Z, Json::object().set("Q", aux_set(Q))));
    aux_check_set(what + ": exactPlus", dyn::priv_poly_exact_plus(Z, Q),
                  aux_call("exactPlus", Z, Json::object().set("Q", aux_set(Q))));
    aux_check_set(what + ": linComb", dyn::priv_poly_lin_comb(Z, Q),
                  aux_call("linComb", Z, Json::object().set("Q", aux_set(Q))));
    const Zonotope W(rnd.vector(n).squeeze(-1), rnd.matrix(3, n));
    aux_check_set(what + ": plusZonotope", dyn::priv_poly_plus(Z, W),
                  aux_call("plusZonotope", Z,
                           Json::object()
                               .set("Zc", aux_scalars(W.center().data()))
                               .set("ZG", aux_rows(W.generators(), n))));
    // the map by an interval matrix (m, n), one with an infinite bound
    for (int64_t m : {n, int64_t(2)}) {
        const Tensor mid = rnd.matrix(m, n), rad = rnd.matrix(m, n).abs() * 0.1;
        std::vector<double> hi = (mid + rad).data();
        if (m == 2) {
            hi[0] = std::numeric_limits<double>::infinity();
        }
        const Interval M = Interval::matrix(mid - rad, Tensor::from_data(hi, {m, n}));
        aux_check_set(
            what + ": intervalMap " + std::to_string(m), dyn::priv_poly_interval_map(M, Z),
            aux_call(
                "intervalMap", Z,
                Json::object().set("lo", aux_rows(M.inf(), n)).set("hi", aux_rows(M.sup(), n))));
    }
    // the restructuring and the absorption
    aux_check_set(what + ": restructure", dyn::priv_restructure(Z),
                  aux_call("restructure", Z, Json::object()));
    aux_check_set(what + ": absorbIndependent", dyn::priv_absorb_independent(Z, 40),
                  aux_call("absorbIndependent", Z, Json::object().set("above", 40)));
    // the radius and the volume ratio
    test::check(
        aux_same(aux_call("radius", Z, Json::object()).at("value"), dyn::priv_poly_radius(Z)),
        what + ": radius");
    for (double ratio : {0.01, 0.5, 1.0, 3.0}) {
        const Json r =
            aux_call("volumeRatioExceeds", Z, Json::object().set("ratio", aux_scalar(ratio)));
        test::check(r.at("value").boolean == dyn::priv_volume_ratio_exceeds(Z, ratio),
                    what + ": volumeRatioExceeds " + std::to_string(ratio));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("nonlinearSys.polyOps", [](oracle::Random &rnd) {
        // the lean backend only: the sums of the tensors are its own
        if (oracle::pass() != "lean") {
            return;
        }
        // sets through the constructor, of several shapes
        for (const auto &[n, h, p, q] : std::vector<std::array<int64_t, 4>>{
                 {2, 6, 2, 3}, {3, 12, 3, 4}, {4, 20, 4, 6}, {3, 4, 2, 0}}) {
            const std::string what = "random " + std::to_string(n) + "/" + std::to_string(h);
            aux_all(what, rnd, aux_random(rnd, n, h, p, q), aux_random(rnd, n, h / 2, p, 2));
        }
        // sets stored verbatim: equal and constant columns, zero generators
        for (const auto &[n, h, p, q] : std::vector<std::array<int64_t, 4>>{
                 {2, 10, 2, 2}, {3, 15, 2, 5}, {3, 0, 0, 3}, {2, 7, 3, 0}}) {
            const std::string what = "verbatim " + std::to_string(n) + "/" + std::to_string(h);
            aux_all(what, rnd, aux_verbatim(rnd, n, h, p, q), aux_verbatim(rnd, n, 4, 2, 1));
        }
    });
    return test::finish("lean nonlinearSys poly_ops");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
