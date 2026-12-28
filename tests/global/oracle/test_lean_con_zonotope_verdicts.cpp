// test_lean_con_zonotope_verdicts - membership and full dimension proved by exact factors
//
// While the programs are checked, a constrained zonotope holds a point, and it or a bundle is
// full-dimensional, only with factors that prove it in exact arithmetic. The verdicts are those of
// CORALean's HostConZonotope.containsCertified (containsCertified_sound, _near),
// isFullDimCertified (isFullDimCertified_sound) and isFullDimBundleCertified. The constrained
// polynomial zonotope is ConPolyZono.isFullDim (isFullDim_sound).
//
// See also: ConZonotope::contains, ZonoBundle::is_full_dim, ConPolyZono::is_full_dim

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@conZonotope/contains_.m [one-sided]
// ORACLE: contSet/@conZonotope/isFullDim.m [one-sided]
// ORACLE: contSet/@zonoBundle/isFullDim.m [one-sided]
// ORACLE: contSet/@conPolyZono/isFullDim.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/con_poly_zono.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"
#include "verdict_testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// How many verdicts were true and false, over all cases.
int count_true = 0, count_false = 0;

void aux_same(const std::string &what, bool mine, bool theirs) {
    test::check(mine == theirs, what + ": " + std::to_string(mine) + " against the oracle's");
    (mine ? count_true : count_false) += 1;
}

/// A set by the rows of G and of its constraints.
Json aux_wire(const Tensor &c, const Tensor &G, const Tensor &A, const Tensor &b) {
    return Json::object()
        .set("n", Json(c.numel()))
        .set("m", Json(G.size(0)))
        .set("c", lean::wire_scalars(c.data()))
        .set("G", oracle::rows_of(G.matrix_transpose()))
        .set("A", oracle::rows_of(A))
        .set("b", lean::wire_scalars(b.numel() == 0 ? std::vector<double>{} : b.data()));
}

Json aux_wire(const ConZonotope &cz) { return aux_wire(cz.c(), cz.generators(), cz.A(), cz.b()); }

Json aux_wire(const Zonotope &Z) {
    return aux_wire(Z.center(), Z.generators(), Tensor::zeros({0, Z.nr_generators()}),
                    Tensor::zeros({0}));
}

/// The tolerance 0 and the default.
std::vector<double> aux_tolerances() { return {0.0, resolve_tol(std::nullopt)}; }


// Constrained zonotopes ---------------------------------------------------------------------------

/// The verdicts on the points (N, n), one by one.
void aux_points(const std::string &what, const ConZonotope &cz, const Tensor &P) {
    // the proof on the backend pass too, where it is off by default
    const LinProgCheckScope checked("on");
    for (const double tol : aux_tolerances()) {
        const std::vector<double> flags = cz.contains(P, "exact", tol).tensor().data();
        for (int64_t k = 0; k < P.size(0); ++k) {
            const std::vector<double> p = P.slice(0, k, k + 1).data();
            aux_same(what + " at " + std::to_string(tol), flags[std::size_t(k)] == 1.0,
                     oracle::verdict("conZonotope.containsExact",
                                     {{"Z", aux_wire(cz)}, {"p", lean::wire_scalars(p)}}, tol));
        }
    }
}

/// The point c + G x of factors that A leaves free, from the solution of the constraints.
Tensor aux_points_of(oracle::Random &rnd, const ConZonotope &cz, double scale) {
    const Tensor middle = cz.interval().inf() * 0.5 + cz.interval().sup() * 0.5;
    std::vector<Tensor> rows{middle.expand_dims(0)};
    for (int k = 0; k < 6; ++k) {
        rows.push_back((middle + rnd.point(cz.dim()) * scale).expand_dims(0));
    }
    return Tensor::concat(rows, 0);
}

void aux_contains(oracle::Random &rnd) {
    const std::vector<std::vector<int64_t>> sizes{{2, 5, 1}, {3, 6, 2}, {1, 3, 1}};
    for (const std::vector<int64_t> &size : sizes) {
        const int64_t n = size[0];
        const ConZonotope cz = rnd.con_zonotope(n, size[1], size[2]);
        aux_points("random", cz, aux_points_of(rnd, cz, 0.3));
        aux_points("random, far", cz, aux_points_of(rnd, cz, 3.0));
        // points on the boundary, up to their rounding
        aux_points("supports", cz, cz.support_vector(rnd.direction(n)).x.expand_dims(0));
    }
    // the segment x = xi, xi1 + xi2 = 1, its ends and points off it
    const ConZonotope segment(Tensor::zeros({2}), Tensor::eye(2), Tensor({{1.0, 1.0}}),
                              Tensor::ones({1}));
    aux_points("a segment", segment,
               Tensor({{0.5, 0.5}, {1.0, 0.0}, {0.5, 0.6}, {1.5, -0.5}, {0.1, 0.9}, {0.3, 0.7}}));
    // no factor, no point, no constraint
    const ConZonotope point(Tensor({2.0, 3.0}), Tensor::zeros({0, 2}));
    aux_points("a point", point, Tensor({{2.0, 3.0}, {2.0, 3.1}}));
    const ConZonotope empty(Tensor::zeros({1}), Tensor::ones({1, 1}), Tensor({{1.0}}),
                            Tensor({2.0}));
    aux_points("the empty set", empty, Tensor({{0.0}, {2.0}}));
    aux_points("a box", ConZonotope(Tensor::zeros({2}), Tensor::eye(2)),
               Tensor({{1.0, -1.0}, {1.0 + 0x1p-52, 0.0}, {1.001, 0.0}, {0.0, 0.0}}));
}

/// The verdict on full dimension.
void aux_full(const std::string &what, const ConZonotope &cz) {
    const LinProgCheckScope checked("on");
    for (const double tol : aux_tolerances()) {
        aux_same(what, cz.is_full_dim(tol),
                 oracle::verdict("conZonotope.isFullDimExact", {{"Z", aux_wire(cz)}}, tol));
    }
}

void aux_full_dim(oracle::Random &rnd) {
    aux_full("random", rnd.con_zonotope(2, 5, 1));
    aux_full("random", rnd.con_zonotope(3, 6, 2));
    aux_full("too few free factors", rnd.con_zonotope(3, 4, 2));
    // a segment, a set whose factors the box pins, one with a pinned factor beside free ones
    const Tensor eye = Tensor::eye(2), one = Tensor::ones({1});
    aux_full("a segment", ConZonotope(Tensor::zeros({2}), eye, Tensor({{1.0, 1.0}}), one));
    aux_full("pinned", ConZonotope(Tensor::zeros({2}), eye, Tensor({{1.0, 1.0}}), one * 2.0));
    aux_full("one pinned factor",
             ConZonotope(Tensor::zeros({2}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}),
                         Tensor({{0.0, 0.0, 1.0}}), one));
    aux_full("empty", ConZonotope(Tensor::zeros({2}), eye, Tensor({{1.0, 1.0}}), one * 3.0));
    aux_full("a zonotope", ConZonotope(Tensor::zeros({2}), eye));
    aux_full("a thin zonotope",
             ConZonotope(Tensor::zeros({2}), Tensor({{1.0, 0.0}, {0.0, 1e-15}})));
    aux_full("a flat zonotope", ConZonotope(Tensor::zeros({2}), Tensor({{1.0, 2.0}, {2.0, 4.0}})));
    aux_full("a point", ConZonotope(Tensor::zeros({2}), Tensor::zeros({0, 2})));
}


// Bundles -----------------------------------------------------------------------------------------

void aux_bundle(const std::string &what, const ZonoBundle &bundle) {
    const LinProgCheckScope checked("on");
    Json members = Json::array();
    for (const Zonotope &Z : bundle.zonotopes()) {
        members.push(aux_wire(Z));
    }
    for (const double tol : aux_tolerances()) {
        aux_same(what, bundle.is_full_dim(tol),
                 oracle::verdict("zonoBundle.isFullDimExact",
                                 {{"members", members}, {"Z", aux_wire(bundle.con_zonotope())}},
                                 tol));
    }
}

void aux_bundles(oracle::Random &rnd) {
    aux_bundle("random", rnd.zono_bundle(2, 2, 3));
    aux_bundle("random", rnd.zono_bundle(2, 3, 4));
    aux_bundle("random", rnd.zono_bundle(3, 2, 5));
    // two boxes that touch in a face, overlap, and are apart
    const Tensor eye = Tensor::eye(2), zero = Tensor::zeros({2});
    for (const double shift : {2.0, 1.9, 2.5}) {
        aux_bundle("boxes", ZonoBundle({Zonotope(zero, eye), Zonotope(Tensor({shift, 0.1}), eye)}));
    }
    aux_bundle("a flat member",
               ZonoBundle({Zonotope(zero, eye), Zonotope(zero, Tensor({{1.0, 1.0}}))}));
    aux_bundle("one member", ZonoBundle(std::vector<Zonotope>{Zonotope(zero, eye)}));
}


// Constrained polynomial zonotopes ----------------------------------------------------------------

void aux_poly(const std::string &what, const ConPolyZono &S) {
    aux_same(what, S.is_full_dim(),
             lean::ask("conPolyZono.isFullDim", {{"cPZ", cora::lean::ConPolyZono(S)}})
                 .get<bool>("value"));
}

void aux_polys(oracle::Random &rnd) {
    const Tensor c = rnd.point(2), G = rnd.matrix(2, 2), GI = rnd.matrix(3, 2);
    const Exponents E{{1, 0}, {1, 1}}, EC{{0, 0}, {1, 0}};
    const std::vector<int64_t> id{1, 2};
    // the row a0 + a1 alpha1 = b holds at alpha = 0 for b = a0 only
    const Tensor A({{0.5, 1.0}});
    aux_poly("a row that holds at zero", ConPolyZono(c, G, E, A, Tensor({0.5}), EC, GI, id));
    aux_poly("a row that does not", ConPolyZono(c, G, E, A, Tensor({0.7}), EC, GI, id));
    aux_poly("one generator", ConPolyZono(c, G, E, A, Tensor({0.5}), EC, rnd.matrix(1, 2), id));
    aux_poly("dependent generators only",
             ConPolyZono(c, G, E, A, Tensor({0.5}), EC, Tensor::zeros({0, 2}), id));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("conZonotope.containsExact")) {
        return test::finish("lean con_zonotope verdicts");
    }
    oracle::run("conZonotope.containsExact", aux_contains);
    oracle::run("conZonotope.isFullDimExact", aux_full_dim);
    oracle::run("zonoBundle.isFullDimExact", aux_bundles);
    oracle::run("conPolyZono.isFullDim", aux_polys);
    test::check(count_true > 50 && count_false > 50, "both verdicts occur");
    return test::finish("lean con_zonotope verdicts");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
