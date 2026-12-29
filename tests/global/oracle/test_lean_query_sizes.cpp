// test_lean_query_sizes - dim, size, length, isscalar and isnan against CORALean
//
// The request holds the raw fields of one object (`query.<name>`), the reply what CORALean reads
// off the structure it parses from them. CORA.cpp's object of the same raw fields answers the same,
// the dimension through the base class ContSet too, and every member of a batch. The queries have
// nothing to prove (kind `query`); isnan has a theorem.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@capsule/dim.m [query]
// ORACLE: contSet/@contSet/dim.m [query]
// ORACLE: contSet/@emptySet/dim.m [query]
// ORACLE: contSet/@fullspace/dim.m [query]
// ORACLE: contSet/@interval/dim.m [query]
// ORACLE: contSet/@levelSet/dim.m [query]
// ORACLE: contSet/@polygon/dim.m [query]
// ORACLE: contSet/@polytope/dim.m [query]
// ORACLE: contSet/@probZonotope/dim.m [query]
// ORACLE: contSet/@spectraShadow/dim.m [query]
// ORACLE: contSet/@zonoBundle/dim.m [query]
// ORACLE: contSet/@zonotope/dim.m [query]
// ORACLE: contSet/@interval/size.m [query]
// ORACLE: contSet/@interval/length.m [query]
// ORACLE: contSet/@interval/isscalar.m [query]
// ORACLE: contSet/@interval/isnan.m
// ORACLE: contSet/@capsule/isnan.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;
using cora::tensor::Expr;
using oracle::fields;
using oracle::wire;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The dimension that CORALean reads off the object of the class and its raw fields.
void aux_same_dim(const std::string &cls, const lean::Operand &set, const ContSet &S) {
    const lean::Reply reply = lean::ask("query.dim", {{"class", cls}, set});
    test::check(S.dim() == reply.get<int64_t>("value"), cls + ": dim");
}

/// The raw center and generators (n, m) of a zonotope.
Json aux_raw(const Tensor &c, const Tensor &G) {
    Json out = Json::object();
    out.set("c", wire(c)).set("G", wire(G));
    return out;
}

/// Zonotopes, bundles, means and boxes of the dimensions 1 and 4, without and with generators.
void aux_generator_sets(oracle::Random &rnd) {
    for (const int64_t n : {1, 4}) {
        for (const int64_t m : {0, 3}) {
            const Tensor c = rnd.point(n), G = rnd.matrix(n, m);
            const Zonotope Z(c, G.matrix_transpose());
            const Json raw = aux_raw(c, G);
            aux_same_dim("zonotope", {"set", lean::Wire(raw, oracle::dtype())}, Z);
            Json bundle = Json::object(), probability = Json::object(), list = Json::array();
            list.push(raw).push(raw);
            bundle.set("Zs", list);
            aux_same_dim("zonoBundle", {"set", lean::Wire(bundle, oracle::dtype())},
                         ZonoBundle({Z, Z}));
            probability.set("Z", raw);
            // a probabilistic zonotope is no ContSet: it has the dimension of its means
            const lean::Reply means =
                lean::ask("query.dim", {{"class", "probZonotope"},
                                        {"set", lean::Wire(probability, oracle::dtype())}});
            test::check(ProbZonotope(Z, rnd.matrix(2, n)).dim() == means.get<int64_t>("value"),
                        "probZonotope: dim");
            // the box of the center, and the empty box
            aux_same_dim("interval", fields("set", {{"inf", wire(c)}, {"sup", wire(c + 1.0)}}),
                         Interval(c, c + 1.0));
            aux_same_dim("interval", fields("set", {{"empty", Json(true)}, {"n", Json(n)}}),
                         Interval::empty(n));
        }
        // a batch: every member has the dimension of the batch
        const Tensor c = rnd.matrix(3, n);
        const Zonotope batch(c, Tensor::zeros({3, 2, n}));
        for (int64_t b = 0; b < 3; ++b) {
            const Json raw = aux_raw(c.slice(0, b, b + 1).squeeze(0), Tensor::zeros({n, 2}));
            aux_same_dim("zonotope", {"set", lean::Wire(raw, oracle::dtype())}, batch);
        }
    }
}

/// Capsules, ellipsoids, polytopes in both forms and spectrahedral shadows.
void aux_convex_sets(oracle::Random &rnd) {
    for (const int64_t n : {1, 3}) {
        const Tensor c = rnd.point(n), g = rnd.point(n), M = rnd.matrix(n, n);
        aux_same_dim(
            "capsule",
            fields("set", {{"c", wire(c)}, {"g", wire(g)}, {"r", Json(lean::Tensor::encode(1.0))}}),
            Capsule(c, g, 1.0));
        const Tensor Q = M.matmul(M.matrix_transpose());
        aux_same_dim("ellipsoid", fields("set", {{"Q", wire(Q)}, {"q", wire(c)}}), Ellipsoid(c, Q));
        for (const int64_t rows : {0, 1, 4}) {
            const Tensor A = rnd.matrix(rows, n), b = rnd.matrix(rows, 1).squeeze(-1);
            aux_same_dim("polytope", fields("set", {{"A", wire(A)}, {"b", wire(b)}}),
                         Polytope(A, b));
            const Tensor V = rnd.matrix(n, rows);
            aux_same_dim("polytope", fields("set", {{"V", wire(V)}}),
                         Polytope(V.matrix_transpose()));
        }
        // a shadow of two matrices of size 2
        const Tensor A0 = Tensor::eye(2), A1 = Tensor::zeros({2, 2}), G = rnd.matrix(n, 1);
        Json list = Json::array();
        list.push(wire(A1));
        aux_same_dim("spectraShadow",
                     fields("set", {{"A0", wire(A0)}, {"A", list}, {"c", wire(c)}, {"G", wire(G)}}),
                     SpectraShadow(Tensor::stack({A0, A1}), c, G.matrix_transpose()));
    }
}

/// Level sets, polygons and the sets without numbers.
void aux_other_sets(oracle::Random &rnd) {
    for (const int64_t n : {1, 3}) {
        const Expr f = Expr::var(int(n - 1)) * Expr::var(0) - 1.0;
        Json trees = Json::array();
        trees.push(
            Json::parse(f.to_json(int(n), [](double v) { return lean::Tensor::encode(v); })));
        aux_same_dim("levelSet", fields("set", {{"n", Json(n)}, {"f", trees}}),
                     LevelSet(f, n, CompOp::le));
        aux_same_dim("emptySet", fields("set", {{"n", Json(n)}}), EmptySet(n));
        aux_same_dim("fullspace", fields("set", {{"n", Json(n)}}), Fullspace(n));
    }
    // a polygon of 3 and of 6 vertices has the dimension of the plane
    for (const int64_t p : {3, 6}) {
        const Tensor V = rnd.matrix(2, p);
        Json piece = Json::object(), pieces = Json::array();
        piece.set("V", wire(V));
        pieces.push(piece);
        aux_same_dim("polygon", fields("set", {{"pieces", pieces}}), Polygon(V.matrix_transpose()));
    }
}

void aux_dim(oracle::Random &rnd) {
    aux_generator_sets(rnd);
    aux_convex_sets(rnd);
    aux_other_sets(rnd);
}

/// size, length and isscalar of an interval of the raw bounds, a vector or a matrix.
void aux_same_shape(const std::string &what, const Interval &I, const Tensor &inf,
                    const Tensor &sup) {
    const lean::Operand set = fields("set", {{"inf", wire(inf)}, {"sup", wire(sup)}});
    const lean::Operand matrix{"matrix", I.elem_rank() == 2};
    const lean::Reply size = lean::ask("query.size", {{"class", "interval"}, set, matrix});
    test::check(I.elem_shape() == size.get<std::vector<int64_t>>("value"), what + ": size");
    const lean::Reply length = lean::ask("query.length", {set, matrix});
    test::check(I.length() == length.get<int64_t>("value"), what + ": length");
    const lean::Reply scalar = lean::ask("query.isscalar", {set, matrix});
    test::check(I.is_scalar() == scalar.get<bool>("value"), what + ": isscalar");
}

/// Every small shape, a length of 0 included, and every member of a batch.
void aux_shapes(oracle::Random &rnd) {
    for (const int64_t r : {0, 1, 3}) {
        const Tensor v = rnd.matrix(r, 1).squeeze(-1);
        aux_same_shape("vector", Interval(v, v + 1.0), v, v + 1.0);
        for (const int64_t c : {0, 1, 4}) {
            const Tensor M = rnd.matrix(r, c);
            aux_same_shape("matrix", Interval::matrix(M, M + 1.0), M, M + 1.0);
        }
    }
    const Tensor inf = rnd.matrix(2, 3);
    const Interval batch(inf, inf + 1.0);
    for (int64_t b = 0; b < 2; ++b) {
        aux_same_shape("batch", batch, inf.slice(0, b, b + 1).squeeze(0),
                       inf.slice(0, b, b + 1).squeeze(0) + 1.0);
    }
}

/// An interval with a NaN at the positions given in either bound, or none.
void aux_same_isnan(const Tensor &inf, const std::vector<int64_t> &in_inf,
                    const std::vector<int64_t> &in_sup, bool matrix) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> lower = inf.data(), upper = (inf + 1.0).data();
    for (const int64_t k : in_inf) {
        lower[std::size_t(k)] = nan;
    }
    for (const int64_t k : in_sup) {
        upper[std::size_t(k)] = nan;
    }
    const Tensor lo = Tensor::like(inf, lower, inf.shape()),
                 hi = Tensor::like(inf, upper, inf.shape());
    const Interval I = matrix ? Interval::matrix(lo, hi) : Interval(lo, hi);
    const lean::Reply reply =
        lean::ask("query.isnan", {{"class", "interval"},
                                  fields("set", {{"inf", wire(inf)}, {"sup", wire(inf + 1.0)}}),
                                  {"nanInf", in_inf},
                                  {"nanSup", in_sup}});
    test::check(I.isnan() == reply.get<bool>("value"), "interval: isnan");
}

/// No NaN, one in the lower, in the upper and in both bounds; capsules, whose data are finite.
void aux_isnan(oracle::Random &rnd) {
    for (const int64_t n : {1, 4}) {
        const Tensor v = rnd.point(n), M = rnd.matrix(2, n);
        for (const Tensor *x : {&v, &M}) {
            const bool matrix = x->ndim() == 2;
            const int64_t last = x->numel() - 1;
            aux_same_isnan(*x, {}, {}, matrix);
            aux_same_isnan(*x, {0}, {}, matrix);
            aux_same_isnan(*x, {}, {last}, matrix);
            aux_same_isnan(*x, {last}, {0}, matrix);
        }
        const Tensor c = rnd.point(n), g = rnd.point(n);
        const lean::Reply reply = lean::ask(
            "query.isnan",
            {{"class", "capsule"},
             fields("set",
                    {{"c", wire(c)}, {"g", wire(g)}, {"r", Json(lean::Tensor::encode(2.0))}})});
        test::check(Capsule(c, g, 2.0).isnan() == reply.get<bool>("value"), "capsule: isnan");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("query.dim")) {
        return test::finish("lean query sizes");
    }
    oracle::run("query.dim", aux_dim);
    oracle::run("query.size", aux_shapes);
    oracle::run("query.isnan", aux_isnan);
    return test::finish("lean query sizes");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
