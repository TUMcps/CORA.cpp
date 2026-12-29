// test_lean_proved_points - points of sets that are proved to lie in them
//
// While the programs are checked, the centers, the vertices and the random points of a set are
// given only if exact arithmetic proves that they lie in it, up to 1e-8 or that share of a
// coordinate. CORALean checks the same points with the same hints of the solver
// (ExactConZonotope.pointsCertified_near, HalfspaceRows.pointsCertified_within,
// Ellipsoid.pointsCertified_near, ConPolyZono.pointsCertified_near, Polygon.pointsCertified_sound,
// SpectraShadow.pointsCertified_near) and returns them; points beside the set it does not.
//
// See also: Polytope::vertices, ConZonotope::center, SpectraShadow::rand_point

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polytope/vertices_.m [one-sided]
// ORACLE: contSet/@polytope/randPoint_.m
// ORACLE: contSet/@conZonotope/center.m
// ORACLE: contSet/@conZonotope/vertices_.m [one-sided]
// ORACLE: contSet/@conZonotope/randPoint_.m
// ORACLE: contSet/@zonoBundle/center.m
// ORACLE: contSet/@zonoBundle/vertices_.m [one-sided]
// ORACLE: contSet/@zonoBundle/randPoint_.m
// ORACLE: contSet/@ellipsoid/randPoint_.m
// ORACLE: contSet/@conPolyZono/randPoint_.m
// ORACLE: contSet/@polygon/randPoint_.m
// ORACLE: contSet/@polygon/enclosePoints.m
// ORACLE: contSet/@zonotope/enclosePoints.m
// ORACLE: contSet/@spectraShadow/center.m
// ORACLE: contSet/@spectraShadow/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_oracle_testing.h"
#include "constructor_testing.h"
#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/ellipsoid.h"
#include "cora/global/oracle/polygon.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "sets/con_poly_zono/private/priv.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_require_proved.h"
#include "sets/ellipsoid/private/priv.h"
#include "sets/spectra_shadow/private/priv_exact_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"
#include "spectra_shadow_oracle_testing.h"
#include "testing.h"
#include "verdict_testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Rows = std::vector<std::vector<double>>;

/// The points (N, n) as rows.
Rows aux_rows(const Tensor &P) {
    Rows rows;
    rows.reserve(std::size_t(P.size(0)));
    for (int64_t k = 0; k < P.size(0); ++k) {
        rows.push_back(P.slice(0, k, k + 1).data());
    }
    return rows;
}

/// The points as the op returns them; false where it proves nothing.
bool aux_given(const std::string &op, const std::vector<std::pair<const char *, Json>> &operands,
               const Rows &points) {
    std::vector<lean::Operand> all;
    all.reserve(operands.size() + 1);
    for (const auto &[name, value] : operands) {
        all.emplace_back(name, lean::Wire(value, oracle::dtype()));
    }
    all.emplace_back("points", lean::Wire(lean::wire_rows(points), oracle::dtype()));
    const Json P = lean::ask(op.c_str(), all).get<Json>("P");
    if (P.kind == Json::Kind::null) {
        return false;
    }
    test::check(P.dump() == lean::wire_rows(points).dump(), op + ": the points, bit for bit");
    return true;
}

/// The tolerance of the points for the wire.
Json aux_tol() { return lean::wire_scalar(kPointsProved); }


// The sets ----------------------------------------------------------------------------------------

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

/// The solver's factors of every point.
Json aux_factors(const ConZonotope &cz, const Rows &points) {
    // zeros where the solver finds none
    const HostConZonotope H = priv_host_con_zonotope(cz);
    Rows X;
    X.reserve(points.size());
    for (const std::vector<double> &p : points) {
        X.push_back(priv_point_factors(H, p).value_or(std::vector<double>(std::size_t(H.m))));
    }
    return lean::wire_rows(X);
}

bool aux_proved(const Polytope &P, const Rows &points) {
    return aux_given("polytope.provedPoints", {{"P", oracle::rows_of(P)}, {"tol", aux_tol()}},
                     points);
}

/// By the solver's factors, a row per point.
bool aux_proved(const ConZonotope &cz, const Rows &points) {
    return aux_given("conZonotope.provedPoints",
                     {{"Z", aux_wire(cz.c(), cz.generators(), cz.A(), cz.b())},
                      {"factors", aux_factors(cz, points)},
                      {"tol", aux_tol()}},
                     points);
}

/// By factors of all members.
bool aux_proved(const ZonoBundle &B, const Rows &points) {
    // the members, zonotopes without constraints
    Json members = Json::array();
    for (const Zonotope &Z : B.zonotopes()) {
        members.push(aux_wire(Z.center(), Z.generators(), Tensor::zeros({0, Z.nr_generators()}),
                              Tensor::zeros({0})));
    }
    // one vector of factors for all members
    return aux_given("zonoBundle.provedPoints",
                     {{"n", Json(B.dim())},
                      {"members", members},
                      {"factors", aux_factors(B.con_zonotope(), points)},
                      {"tol", aux_tol()}},
                     points);
}

/// By the solutions of the matrix inequality next to the points.
bool aux_proved(const SpectraShadow &S, const Rows &points) {
    // the largest distance is the bound that is asked for
    const ShadowRows rows = priv_shadow_rows(S.A());
    Json hints = Json::array();
    double reach = 0.0;
    for (const std::vector<double> &p : points) {
        std::vector<double> beta = priv_shadow_nearest(S, p).x;
        beta.pop_back();
        hints.push(lean::wire_rows(priv_shadow_hints(S, rows, beta)));
        reach = std::max(reach, priv_shadow_reach(p, kPointsProved));
    }
    return aux_given("spectraShadow.provedPoints",
                     {{"S", oracle::shadow_wire(S)},
                      {"H", oracle::rows_of(rows.H)},
                      {"hints", hints},
                      {"reach", lean::wire_scalar(reach)}},
                     points);
}

bool aux_proved(const Polygon &P, const Rows &points) {
    return aux_given("polygon.provedPoints", {{"pgon", lean::Wire(lean::Polygon(P)).json}}, points);
}

/// The points of a set are proved by the oracle, and one of them moved far away is not.
template <class S>
void aux_points(const std::string &what, const S &set, const Tensor &points) {
    const Rows rows = aux_rows(points.ndim() == 1 ? points.expand_dims(0) : points);
    test::check(!rows.empty() && aux_proved(set, rows), what + ": proved");
    Rows moved = rows;
    for (double &x : moved.back()) {
        x += 100.0;
    }
    test::check(!aux_proved(set, moved), what + ": a point beside the set");
}


// The operations ----------------------------------------------------------------------------------

/// The center, the vertices and the random points of the set.
template <class S>
void aux_all(const std::string &what, const S &set, const std::vector<std::string> &types) {
    Rng rng(11);
    for (const std::string &type : types) {
        aux_points(what + ", " + type, set, set.rand_point(4, type, rng));
    }
}

void aux_polytopes(oracle::Random &rnd) {
    for (const int64_t n : {2, 3}) {
        const Polytope P(rnd.zonotope(n, n + 2).polytope().constraints().A,
                         rnd.zonotope(n, n + 2).polytope().constraints().b);
        // a slice, whose points hold an equality only up to rounding
        const Polytope flat(P.A(), P.b(), rnd.matrix(1, n), Tensor::zeros({1}));
        aux_points("a polytope, vertices", P, P.vertices());
        aux_all("a polytope", P, {"standard", "extreme", "uniform:hitAndRun"});
        if (!flat.representsa("emptySet")) {
            aux_points("a slice, vertices", flat, flat.vertices());
            aux_all("a slice", flat, {"standard"});
        }
    }
}

void aux_con_zonotopes(oracle::Random &rnd) {
    const std::vector<std::vector<int64_t>> sizes{{2, 5, 1}, {3, 6, 2}, {2, 4, 3}};
    for (const std::vector<int64_t> &size : sizes) {
        // n, the generators, the constraints
        const ConZonotope cz = rnd.con_zonotope(size[0], size[1], size[2]);
        aux_points("a constrained zonotope, center", cz, cz.center());
        aux_points("a constrained zonotope, vertices", cz, cz.vertices());
        aux_all("a constrained zonotope", cz, {"standard", "extreme", "uniform"});
    }
}

void aux_bundles(oracle::Random &rnd) {
    for (const int64_t n : {2, 3}) {
        const ZonoBundle B = rnd.zono_bundle(n, 2, n + 1);
        if (B.representsa("emptySet")) {
            continue;
        }
        aux_points("a bundle, center", B, B.center());
        aux_points("a bundle, vertices", B, B.vertices());
        aux_all("a bundle", B, {"standard", "extreme"});
    }
}

void aux_ellipsoids(oracle::Random &rnd) {
    for (const int64_t n : {2, 3, 4}) {
        // of full rank, and flat
        for (const int64_t rank : {n, n - 1}) {
            const Tensor G = rnd.matrix(n, rank);
            const Tensor Q = G.matmul(G.matrix_transpose());
            const Ellipsoid E(rnd.point(n), (Q + Q.matrix_transpose()) * 0.5);
            for (const std::string type : {"standard", "extreme"}) {
                Rng rng(7);
                const Tensor P = E.rand_point(4, type, rng);
                const Json wire = lean::Wire(lean::Ellipsoid(E)).json;
                const auto proved = [&](const Tensor &points) {
                    return aux_given("ellipsoid.provedPoints",
                                     {{"E", wire},
                                      {"w", lean::wire_rows(priv_point_solutions(E, points))},
                                      {"tol", aux_tol()}},
                                     aux_rows(points));
                };
                test::check(proved(P), "an ellipsoid, " + type);
                test::check(!proved(P + 100.0), "an ellipsoid, points beside it");
            }
        }
    }
}

void aux_con_poly_zonos(oracle::Random &rnd) {
    for (int k = 0; k < 3; ++k) {
        const ConPolyZono random = oracle::con_poly_zono(rnd, {2, 4, 3, 2, 1, 2});
        // the constraint through zero, so that the set has points
        const ConPolyZono S(random.c(), random.generators(), random.exponents(), random.A(),
                            random.b() * 0.0, random.constraint_exponents(),
                            random.independent_generators(), random.ids());
        for (const bool extreme : {false, true}) {
            // the points of rand_point with the factors that the search ends with
            Rng rng(5), again(5);
            const RandomFactors r = priv_rand_factors(S, 3, extreme, rng);
            const Tensor P = S.rand_point(3, extreme ? "extreme" : "standard", again);
            test::check(P.data() == r.points, "a constrained polynomial zonotope: the points");
            Rows factors = r.factors;
            const auto proved = [&] {
                return aux_given("conPolyZono.provedPoints",
                                 {{"cPZ", lean::Wire(lean::ConPolyZono(S)).json},
                                  {"factors", lean::wire_rows(factors)},
                                  {"tol", aux_tol()}},
                                 aux_rows(P));
            };
            // these factors, and none of them moved
            test::check(proved(), "a constrained polynomial zonotope");
            factors.front().front() += 0.5;
            test::check(!proved(), "a constrained polynomial zonotope, other factors");
        }
    }
}

void aux_polygons(oracle::Random &rnd) {
    for (int k = 0; k < 3; ++k) {
        const Polygon P(std::vector<Polytope>{Polytope(rnd.zonotope(2, 4).vertices()),
                                              Polytope(rnd.zonotope(2, 3).vertices())});
        Rng rng(3);
        const Tensor X = P.rand_point(10, rng);
        aux_points("a polygon", P, X);
    }
}

/// The zonotope and the polygon around a cloud hold every point of it.
void aux_clouds(oracle::Random &rnd) {
    for (const int64_t n : {2, 3}) {
        const Tensor X = rnd.matrix(9, n);
        for (const std::string method : {"maiga", "stursberg"}) {
            aux_points("around points, " + method, ConZonotope(Zonotope::enclose_points(X, method)),
                       X);
        }
    }
    for (int k = 0; k < 10; ++k) {
        const Tensor X = rnd.matrix(12, 2);
        aux_points("a polygon around points", Polygon::enclose_points(X), X);
    }
}

void aux_shadows(oracle::Random &rnd) {
    for (const auto &shadows : {oracle::linear_shadows(rnd), oracle::block_shadows(rnd)}) {
        for (const auto &[what, S] : shadows) {
            aux_points(what + ", center", S, S.center());
            aux_all(what, S, {"standard"});
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("polytope.provedPoints")) {
        return test::finish("lean proved points");
    }
    // the proofs on the backend pass too, where they are off by default
    const LinProgCheckScope checked("on");
    oracle::run("polytope.provedPoints", aux_polytopes);
    oracle::run("conZonotope.provedPoints", aux_con_zonotopes);
    oracle::run("zonoBundle.provedPoints", aux_bundles);
    oracle::run("ellipsoid.provedPoints", aux_ellipsoids);
    oracle::run("conPolyZono.provedPoints", aux_con_poly_zonos);
    oracle::run("polygon.provedPoints", aux_polygons);
    oracle::run("conZonotope.provedPoints", aux_clouds);
    oracle::run("spectraShadow.provedPoints", aux_shadows);
    return test::finish("lean proved points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
