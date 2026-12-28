// test_lean_ellipsoid_verdicts - verdicts on ellipsoids that exact arithmetic proves
//
// While the programs are checked, an ellipsoid with an interior contains a set, and a direction is
// bad for a difference, only with a proof, and two ellipsoids are apart only with one. The verdicts
// are those of CORALean's Ellipsoid.containsExact (containsExact_sound), containsWeighted
// (containsWeighted_sound, the weights handed over), meetsShifted (meetsShifted_apart) and
// isBadDirExact (isBadDirExact_sound).
//
// See also: Ellipsoid::contains, Ellipsoid::is_intersecting, Ellipsoid::is_bad_dir

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@ellipsoid/contains_.m [one-sided]
// ORACLE: contSet/@ellipsoid/isIntersecting_.m [one-sided]
// ORACLE: contSet/@ellipsoid/isBadDir.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "sets/ellipsoid/private/priv_exact_shape.h"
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

Json aux_wire(const Ellipsoid &E) {
    return Json::object()
        .set("n", Json(E.dim()))
        .set("Q", oracle::rows_of(E.Q()))
        .set("q", lean::wire_scalars(E.q().data()));
}

/// The tolerance 0 and the default.
std::vector<double> aux_tolerances() { return {0.0, resolve_tol(std::nullopt)}; }


// Containment -------------------------------------------------------------------------------------

/// A point, also as an intersection.
void aux_point(const std::string &what, const Ellipsoid &E, const Tensor &p) {
    const Json S = Json::object().set("c", lean::wire_scalars(p.data()));
    for (const double tol : aux_tolerances()) {
        const bool theirs =
            oracle::verdict("ellipsoid.containsExact", {{"E", aux_wire(E)}, {"S", S}}, tol);
        aux_same(what, E.contains(p, "exact", tol).all(), theirs);
        aux_same(what + ", met", E.is_intersecting(p, tol).all(), theirs);
    }
}

/// A zonotope by its center and generators.
void aux_zonotope(const std::string &what, const Ellipsoid &E, const Zonotope &Z) {
    const Json S = Json::object()
                       .set("c", lean::wire_scalars(Z.center().data()))
                       .set("G", oracle::rows_of(Z.generators()));
    for (const double tol : aux_tolerances()) {
        aux_same(what, E.contains(Z, "exact", tol),
                 oracle::verdict("ellipsoid.containsExact", {{"E", aux_wire(E)}, {"S", S}}, tol));
    }
}

/// A box by its bounds.
void aux_box(const std::string &what, const Ellipsoid &E, const Interval &I) {
    const Json S = Json::object()
                       .set("inf", lean::wire_scalars(I.inf().data()))
                       .set("sup", lean::wire_scalars(I.sup().data()));
    for (const double tol : aux_tolerances()) {
        aux_same(what, E.contains(I, "exact", tol),
                 oracle::verdict("ellipsoid.containsExact", {{"E", aux_wire(E)}, {"S", S}}, tol));
    }
}

/// An ellipsoid by its shape.
void aux_ellipsoid(const std::string &what, const Ellipsoid &E, const Ellipsoid &E2) {
    const Json S = Json::object()
                       .set("c", lean::wire_scalars(E2.q().data()))
                       .set("Q", oracle::rows_of(E2.Q()));
    for (const double tol : aux_tolerances()) {
        aux_same(what, E.contains(E2, "exact", tol),
                 oracle::verdict("ellipsoid.containsExact", {{"E", aux_wire(E)}, {"S", S}}, tol));
    }
}

/// The method approx: weights that prove the containment, and too small ones.
void aux_weights(const std::string &what, const Ellipsoid &E, const Zonotope &Z) {
    const Json S = Json::object()
                       .set("c", lean::wire_scalars(Z.center().data()))
                       .set("G", oracle::rows_of(Z.generators()));
    const ExactBody B = priv_exact_body(Z.center(), Z.generators());
    const auto m = std::size_t(Z.nr_generators() + 1);
    for (const double share : {1.0, 0.5, 1.5}) {
        const std::vector<double> w(m, share / double(m));
        aux_same(what, priv_exact_contains(E, B, w, 0.0),
                 oracle::verdict("ellipsoid.containsExact",
                                 {{"E", aux_wire(E)}, {"S", S}, {"weights", lean::wire_scalars(w)}},
                                 0.0));
    }
}

/// An ellipsoid of dimension n with an interior.
Ellipsoid aux_proper(oracle::Random &rnd, int64_t n) {
    const Tensor A = rnd.matrix(n, n) + Tensor::eye(n);
    return {rnd.point(n), A.matmul(A.matrix_transpose()) + Tensor::eye(n) * 0.1};
}

void aux_contains(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 3}) {
        const Ellipsoid E = aux_proper(rnd, n);
        for (const double scale : {0.2, 0.6, 1.5}) {
            aux_point("a point", E, E.q() + rnd.point(n) * scale);
            const Zonotope Z(E.q() + rnd.point(n) * 0.1, rnd.matrix(4, n) * (0.3 * scale));
            aux_zonotope("a zonotope", E, Z);
            aux_weights("a zonotope by weights", E, Z);
            const Tensor r = rnd.point(n).abs() * scale;
            aux_box("a box", E, Interval(E.q() - r, E.q() + r * 0.7));
            const Ellipsoid S = aux_proper(rnd, n);
            aux_ellipsoid("an ellipsoid", E,
                          Ellipsoid(E.q() + rnd.point(n) * (0.2 * scale), S.Q() * (0.1 * scale)));
            aux_ellipsoid("one center", E, Ellipsoid(E.q(), S.Q() * (0.3 * scale)));
        }
    }
    // the boundary: the unit ball, its own points, and balls that touch it from inside
    const Tensor eye = Tensor::eye(2), zero = Tensor::zeros({2});
    const Ellipsoid ball(zero, eye);
    aux_point("on the boundary", ball, Tensor({0.6, 0.8}));
    aux_point("at the pole", ball, Tensor({1.0, 0.0}));
    aux_point("beside the pole", ball, Tensor({1.0 + 0x1p-40, 0.0}));
    aux_ellipsoid("itself", ball, ball);
    aux_ellipsoid("a touching ball", ball, Ellipsoid(Tensor({0.5, 0.0}), eye * 0.25));
    aux_ellipsoid("a flat one", ball, Ellipsoid(zero, Tensor({{1.0, 0.0}, {0.0, 0.0}})));
    aux_ellipsoid("a flat one beside", ball,
                  Ellipsoid(Tensor({0.0, 0.5}), Tensor({{0.75, 0.0}, {0.0, 0.0}})));
    aux_box("the inscribed box", ball, Interval(Tensor({-0.6, -0.8}), Tensor({0.6, 0.8})));
    aux_zonotope("the unit box", ball, Zonotope(zero, eye));
}


// Intersection ------------------------------------------------------------------------------------

void aux_meets(const std::string &what, const Ellipsoid &E, const Ellipsoid &S) {
    aux_same(what, E.is_intersecting(S),
             oracle::verdict("ellipsoid.isIntersectingExact",
                             {{"E", aux_wire(E)}, {"E2", aux_wire(S)}}, E.tol()));
}

void aux_intersecting(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 3}) {
        for (const double scale : {0.5, 2.0, 6.0}) {
            const Ellipsoid E = aux_proper(rnd, n), S = aux_proper(rnd, n);
            aux_meets("random", E, Ellipsoid(E.q() + rnd.point(n) * scale, S.Q()));
        }
    }
    // balls: one center, touching, a little apart
    const Tensor eye = Tensor::eye(2), zero = Tensor::zeros({2});
    const Ellipsoid ball(zero, eye);
    for (const double x : {0.0, 1.0, 2.0, 2.0 + 0x1p-20, 2.5}) {
        aux_meets("balls", ball, Ellipsoid(Tensor({x, 0.0}), eye));
    }
}


// Directions --------------------------------------------------------------------------------------

void aux_bad_dirs(oracle::Random &rnd) {
    for (const int64_t n : {2, 3}) {
        const Ellipsoid E = aux_proper(rnd, n), S = aux_proper(rnd, n);
        const Ellipsoid same(E.q(), E.Q() * 0.5);
        const Tensor L = rnd.matrix(6, n);
        for (const Ellipsoid &E2 : {S, same}) {
            const std::vector<bool> bad = E.is_bad_dir(E2, L);
            for (int64_t k = 0; k < L.size(0); ++k) {
                const std::vector<double> l = L.slice(0, k, k + 1).data();
                aux_same(
                    "a direction", bad[std::size_t(k)],
                    oracle::verdict(
                        "ellipsoid.isBadDirExact",
                        {{"E", aux_wire(E)}, {"E2", aux_wire(E2)}, {"l", lean::wire_scalars(l)}},
                        E.tol()));
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("ellipsoid.containsExact")) {
        return test::finish("lean ellipsoid verdicts");
    }
    // the proofs on the backend pass too, where they are off by default
    const LinProgCheckScope checked("on");
    oracle::run("ellipsoid.containsExact", aux_contains);
    oracle::run("ellipsoid.isIntersectingExact", aux_intersecting);
    oracle::run("ellipsoid.isBadDirExact", aux_bad_dirs);
    test::check(count_true > 30 && count_false > 30, "both verdicts occur");
    return test::finish("lean ellipsoid verdicts");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
