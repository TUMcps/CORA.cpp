// test_lean_held_sets - enclosures and differences that exact arithmetic proves
//
// While the programs are checked, the unions, the intersections and the zonotopes around
// constrained zonotopes are returned only if a map between the factors proves that they hold their
// sets up to 1e-8, and inner Minkowski differences only if their sum with the subtrahend lies in
// the minuend. CORALean checks the same maps (ExactConZonotope.heldCertified_near), with the same
// answers; a set of half the size it does not accept. The offsets of the polytopes of constrained
// zonotopes and of reduced polytopes are the proved largest values of their rows, and compacted
// rows are proved to give the same set.
//
// See also: Zonotope::unite, ConZonotope::zonotope, Zonotope::mink_diff

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/or.m
// ORACLE: contSet/@zonotope/and_.m
// ORACLE: contSet/@zonotope/minkDiff.m
// ORACLE: contSet/@conZonotope/or.m
// ORACLE: contSet/@conZonotope/zonotope.m
// ORACLE: contSet/@conZonotope/minkDiff.m
// ORACLE: contSet/@conZonotope/reduceConstraints.m
// ORACLE: contSet/@zonoBundle/or.m
// ORACLE: contSet/@conZonotope/zonoBundle.m
// ORACLE: contSet/@conZonotope/polytope.m
// ORACLE: contSet/@zonoBundle/convHull_.m
// ORACLE: contSet/@zonoBundle/encloseTight.m
// ORACLE: contSet/@polytope/zonotope.m
// ORACLE: contSet/@polytope/zonoBundle.m
// ORACLE: contSet/@polytope/reduce.m
// ORACLE: contSet/@polytope/compact_.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/con_zonotope_programs.h"
#include "cora/global/oracle/polytope_programs.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/con_zonotope/private/priv_held.h"
#include "sets/cont_set/private/priv_require_proved.h"
#include "sets/polytope/private/priv.h"
#include "testing.h"
#include "verdict_testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The oracle --------------------------------------------------------------------------------------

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

/// Whether the map proves that T holds S, or the members of a bundle, moved by the shift: by
/// CORA.cpp's check and by the oracle's, which must agree.
bool aux_proved(const std::string &what, const ConZonotope &T, const ConZonotope &S,
                const std::vector<Zonotope> &members, const std::vector<double> &shift,
                const HeldMap &map) {
    const HeldSet held{priv_host_con_zonotope(S), members, shift};
    const HostConZonotope H = priv_host_con_zonotope(T);
    const double reach = priv_held_reach(H);
    // the set that is held, or the members of a bundle
    std::vector<lean::Operand> all;
    const auto put = [&](const char *name, const Json &value) {
        all.emplace_back(name, lean::Wire(value, oracle::dtype()));
    };
    if (members.empty()) {
        put("S", aux_wire(S));
    } else {
        Json list = Json::array();
        for (const Zonotope &Z : members) {
            list.push(aux_wire(ConZonotope(Z)));
        }
        put("members", list);
    }
    put("shift", lean::wire_scalars(shift));
    put("T", aux_wire(T));
    put("reach", lean::wire_scalar(reach));
    // the map
    put("beta", lean::wire_scalars(map.beta));
    put("gamma", lean::wire_rows(map.gamma));
    put("M", lean::wire_rows(map.M));
    put("N", lean::wire_rows(map.N));
    put("P", lean::wire_rows(map.P));
    put("Q", lean::wire_rows(map.Q));
    const bool theirs = lean::ask("conZonotope.heldCertified", all).get<bool>("value");
    test::check(priv_held_proved(held, H, reach, map) == theirs, what + ": the same verdict");
    return theirs;
}

/// The same with the solver's map.
bool aux_held(const std::string &what, const ConZonotope &T, const ConZonotope &S,
              const std::vector<Zonotope> &members, const std::vector<double> &shift) {
    const HostConZonotope H = priv_host_con_zonotope(T);
    const std::optional<HeldMap> map =
        priv_held_map({priv_host_con_zonotope(S), members, shift}, H);
    return map && aux_proved(what, T, S, members, shift, priv_held_in_box(*map, H));
}

/// The set R is proved to hold every set, while the half of it does not hold them all.
void aux_holds(const std::string &what, const ConZonotope &R,
               const std::vector<ConZonotope> &sets) {
    const ConZonotope half(R.c(), R.generators() * 0.5, R.A(), R.b());
    bool all = true;
    for (const ConZonotope &S : sets) {
        test::check(aux_held(what, R, S, {}, {}), what + ": held");
        all = aux_held(what + ", the half", half, S, {}, {}) && all;
    }
    test::check(!all, what + ": not by the half");
}


// The operations ----------------------------------------------------------------------------------

void aux_zonotopes(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 3}) {
        const Zonotope Z1 = rnd.zonotope(n, n + 1), Z2 = rnd.zonotope(n, n + 2);
        const std::vector<ConZonotope> both{ConZonotope(Z1), ConZonotope(Z2)};
        for (const std::string method : {"linprog", "iterative", "parallelotope"}) {
            aux_holds("union, " + method, ConZonotope(Z1.unite(Z2, method)), both);
        }
        // the intersection, as the members of a bundle
        const Zonotope near(Z1.center() + rnd.point(n) * 0.1, Z2.generators());
        const ZonoBundle B({Z1, near});
        for (const std::string method : {"conZonotope", "averaging"}) {
            test::check(aux_held("intersection", ConZonotope(Z1.intersect(near, method)),
                                 B.con_zonotope(), B.zonotopes(), {}),
                        "intersection, " + method + ": held");
        }
        // the sum of the difference and the subtrahend
        const Zonotope S(rnd.point(n), rnd.matrix(2, n) * 0.05);
        const Zonotope M(Z1.center(), Tensor::concat({Z1.generators(), Tensor::eye(n)}, 0));
        const Zonotope D = M.mink_diff(S, "inner");
        const Zonotope sum(D.center(), Tensor::concat({D.generators(), S.generators()}, 0));
        test::check(aux_held("difference", ConZonotope(M), ConZonotope(sum), {}, S.center().data()),
                    "difference: held");
        const Zonotope twice(D.center(),
                             Tensor::concat({D.generators(), S.generators() * 60.0}, 0));
        test::check(
            !aux_held("difference", ConZonotope(M), ConZonotope(twice), {}, S.center().data()),
            "difference: not of a larger subtrahend");
    }
}

void aux_con_zonotopes(oracle::Random &rnd) {
    const std::vector<std::vector<int64_t>> sizes{{1, 3, 1}, {2, 5, 1}, {2, 5, 2}, {3, 6, 2}};
    for (const std::vector<int64_t> &size : sizes) {
        const int64_t n = size[0];
        const ConZonotope cz = rnd.con_zonotope(n, size[1], size[2]);
        const ConZonotope other = rnd.con_zonotope(n, size[1], 1);
        aux_holds("a union of constrained zonotopes", cz.unite(other), {cz, other});
        for (const std::string method : {"nullSpace", "reduce"}) {
            aux_holds("the zonotope, " + method, ConZonotope(cz.zonotope(method)), {cz});
        }
        // the reduced set, or the first constraints alone
        for (const std::optional<int64_t> kept :
             {std::optional<int64_t>(), std::optional<int64_t>(0), std::optional<int64_t>(1)}) {
            const ConZonotope R = cz.reduce_constraints(kept);
            const bool first = R.generators().data() == cz.generators().data();
            test::check(first ? aux_proved("fewer constraints", R, cz, {}, {},
                                           priv_identity_map(priv_host_con_zonotope(cz),
                                                             std::size_t(R.b().numel())))
                              : aux_held("fewer constraints", R, cz, {}, {}),
                        "fewer constraints: held");
        }
        // the difference moved by each corner of the subtrahend lies in the set
        const Zonotope S(rnd.point(n), rnd.matrix(2, n) * 0.02);
        const ConZonotope D = cz.mink_diff(S, "exact").as<ConZonotope>();
        const Tensor corners = S.corners();
        for (int64_t k = 0; k < corners.size(0); ++k) {
            const HeldMap map = priv_selection_map(priv_host_con_zonotope(cz), std::size_t(k),
                                                   std::size_t(corners.size(0)));
            const std::vector<double> corner = corners.slice(0, k, k + 1).data();
            test::check(aux_proved("a difference", cz, D, {}, corner, map), "a difference: held");
            test::check(!aux_proved("a difference", cz, D, {},
                                    (corners.slice(0, k, k + 1) + 1.0).data(), map),
                        "a difference: not moved beside the set");
        }
    }
}

void aux_bundles(oracle::Random &rnd) {
    for (const int64_t n : {2, 3}) {
        const Zonotope Z = rnd.zonotope(n, n + 1);
        const ZonoBundle B({Z, Zonotope(Z.center(), rnd.matrix(n + 1, n))});
        const ZonoBundle C = ZonoBundle::from(rnd.zonotope(n, n + 1));
        const ZonoBundle R = B.unite(C);
        test::check(R.zonotopes().size() == 1, "a union of bundles: one zonotope");
        for (const ZonoBundle &S : {B, C}) {
            test::check(aux_held("a union of bundles", ConZonotope(R.zonotopes().front()),
                                 S.con_zonotope(), S.zonotopes(), {}),
                        "a union of bundles: held");
        }
    }
}

/// The rows, of `cols` numbers each.
std::vector<std::vector<double>> aux_split(const std::vector<double> &values, int64_t cols) {
    std::vector<std::vector<double>> rows;
    for (std::size_t k = 0; k < values.size(); ++k) {
        if (k % std::size_t(cols) == 0) {
            rows.emplace_back();
        }
        rows.back().push_back(values[k]);
    }
    return rows;
}

/// Every member is proved to hold the sets.
void aux_members_hold(const std::string &what, const ZonoBundle &R,
                      const std::vector<ZonoBundle> &sets) {
    for (const Zonotope &Z : R.zonotopes()) {
        for (const ZonoBundle &B : sets) {
            test::check(aux_held(what, ConZonotope(Z), B.con_zonotope(), B.zonotopes(), {}),
                        what + ": held");
        }
    }
}

void aux_hulls_of_bundles(oracle::Random &rnd) {
    for (const int64_t n : {2, 3}) {
        const Zonotope Z = rnd.zonotope(n, n + 1);
        const ZonoBundle B({Z, Zonotope(Z.center(), rnd.matrix(n + 1, n))});
        const ZonoBundle C = ZonoBundle::from(rnd.zonotope(n, n));
        aux_members_hold("the hull of bundles", B.convex_hull(C), {B, C});
        aux_members_hold("the tight enclosure", B.enclose_tight(C, {Tensor::eye(n)}), {B, C});
    }
}

/// The offsets of the rows are at least the oracle's largest values over the constrained zonotope.
void aux_rows_hold(const ConZonotope &cz) {
    const Polytope P = cz.polytope();
    const HostConZonotope H = priv_host_con_zonotope(cz);
    const lean::ConZonotopeData Z{H.n, H.m, H.c, aux_split(H.G, H.m), aux_split(H.A(), H.m), H.b()};
    const std::vector<std::vector<double>> rows = aux_split(P.A().data(), H.n);
    const std::vector<double> b = P.b().data();
    const lean::ConZonotopePrograms theirs = lean::con_zonotope_programs(Z, rows, true);
    for (std::size_t i = 0; i < b.size(); ++i) {
        const auto &support = theirs.directions[i].support;
        test::check(support && support->first <= b[i], "the polytope: a row holds the set");
        // the same bits as CORA.cpp's proved value
        const std::optional<PrivSupport> mine = priv_support(H, rows[i]);
        test::check(support && mine && mine->value == support->first, "the polytope: the value");
    }
}

void aux_of_con_zonotopes(oracle::Random &rnd) {
    const std::vector<std::vector<int64_t>> sizes{{1, 3, 1}, {2, 4, 1}, {2, 5, 2}, {3, 5, 1}};
    for (const std::vector<int64_t> &size : sizes) {
        const ConZonotope cz = rnd.con_zonotope(size[0], size[1], size[2]);
        aux_rows_hold(cz);
        const ZonoBundle B = cz.zono_bundle();
        for (const Zonotope &Z : B.zonotopes()) {
            test::check(aux_held("the bundle", ConZonotope(Z), cz, {}, {}), "the bundle: held");
        }
    }
}

/// The box |x_i| <= 1 cut by 3 random rows, one of them twice.
Polytope aux_polytope(oracle::Random &rnd, int64_t n) {
    const Tensor eye = Tensor::eye(n), C = rnd.matrix(3, n);
    return {Tensor::concat({eye, eye * -1.0, C, C.slice(0, 0, 1) * 2.0}, 0),
            Tensor::concat({Tensor::ones({2 * n}), Tensor({0.5, 0.75, 1.0, 1.5})}, 0)};
}

void aux_of_polytopes(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 3}) {
        const Polytope P = aux_polytope(rnd, n);
        // the zonotopes hold the constrained zonotope that holds the polytope
        const ConZonotope cz = P.con_zonotope("exact:supportFunc");
        test::check(aux_held("of a polytope", ConZonotope(P.zonotope()), cz, {}, {}),
                    "of a polytope: held");
        const ZonoBundle B = P.zono_bundle();
        for (const Zonotope &Z : B.zonotopes()) {
            test::check(aux_held("of a polytope", ConZonotope(Z), cz, {}, {}),
                        "of a polytope: a member is held");
        }
        // fewer rows for the same set
        const Polytope C = P.compact();
        test::check(C.A().size(0) < P.A().size(0), "compact: a row less");
        test::check(oracle::verdict("polytope.isequalRows",
                                    {{"P", oracle::rows_of(P)}, {"S", oracle::rows_of(C)}},
                                    kPointsProved),
                    "compact: the same set");
        // the reduced set by the largest values over the compacted one
        const Polytope R = P.reduce(1, "rand");
        const std::vector<double> b = R.b().data();
        const HostH H = priv_host_h(C.constraints());
        const auto theirs = lean::polytope_programs_certified({H.n, H.A, H.b, H.Ae, H.be},
                                                              aux_split(R.A().data(), n));
        for (std::size_t i = 0; i < b.size(); ++i) {
            test::check(theirs.supports[i].upper && *theirs.supports[i].upper == b[i],
                        "reduce: a row holds the set");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (oracle::available() && oracle::serves("conZonotope.heldCertified")) {
        // the proofs on the backend pass too, where they are off by default
        const LinProgCheckScope checked("on");
        oracle::run("conZonotope.heldCertified", aux_zonotopes);
        oracle::run("conZonotope.heldCertified", aux_con_zonotopes);
        oracle::run("conZonotope.heldCertified", aux_bundles);
        oracle::run("conZonotope.heldCertified", aux_hulls_of_bundles);
        oracle::run("conZonotope.heldCertified", aux_of_con_zonotopes);
        oracle::run("conZonotope.heldCertified", aux_of_polytopes);
    }
    return test::finish("test_lean_held_sets");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
