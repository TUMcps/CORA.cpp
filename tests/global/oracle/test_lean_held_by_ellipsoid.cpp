// test_lean_held_by_ellipsoid - ellipsoids that are proved to hold what they were computed around
//
// While the programs are checked, the union, the hull and the enclosure of ellipsoids and the outer
// ellipsoids of zonotopes and capsules are returned only if exact arithmetic proves that they hold
// their sets, at the tolerance zero. CORALean proves the same (Ellipsoid.containsExact_sound); a
// capsule is the hull of the balls at its ends.
//
// See also: Ellipsoid::unite, Zonotope::ellipsoid, Capsule::ellipsoid

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@ellipsoid/or.m [one-sided]
// ORACLE: contSet/@ellipsoid/convHull_.m [one-sided]
// ORACLE: contSet/@ellipsoid/enclose.m [one-sided]
// ORACLE: contSet/@zonotope/ellipsoid.m [one-sided]
// ORACLE: contSet/@capsule/ellipsoid.m [one-sided]
// ORACLE: contSet/@ellipsoid/and_.m [one-sided]
// ORACLE: contSet/@ellipsoid/zonotope.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "sets/ellipsoid/private/priv_meet_held.h"
#include "testing.h"
#include "verdict_testing.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The ellipsoid with its numbers read exactly.
Json aux_exact(const Ellipsoid &E) {
    return Json::object()
        .set("n", Json(E.dim()))
        .set("Q", oracle::rows_of(E.Q()))
        .set("q", lean::wire_scalars(E.q().data()));
}

/// Whether the oracle proves that E holds the set S on the wire.
bool aux_proved(const Ellipsoid &E, const Json &S) {
    return oracle::verdict("ellipsoid.containsExact", {{"E", aux_exact(E)}, {"S", S}}, 0.0);
}

/// The verdict of an op without a tolerance.
bool aux_ask(const char *op, const std::vector<std::pair<const char *, Json>> &fields) {
    std::vector<lean::Operand> all;
    all.reserve(fields.size());
    for (const auto &[name, value] : fields) {
        all.emplace_back(name, lean::Wire(value, oracle::dtype()));
    }
    return lean::ask(op, all).get<bool>("value");
}

Json aux_wire(const Ellipsoid &S) {
    return Json::object()
        .set("c", lean::wire_scalars(S.q().data()))
        .set("Q", oracle::rows_of(S.Q()));
}

/// Whether E is proved to hold the sets, while a smaller one is not.
void aux_held(const std::string &what, const Ellipsoid &E, const std::vector<Json> &sets) {
    const Ellipsoid less(E.q(), E.Q() * 0.1);
    bool all = true;
    for (const Json &S : sets) {
        test::check(aux_proved(E, S), what + ": held");
        all = all && aux_proved(less, S);
    }
    test::check(!all, what + ": not by a tenth of it");
}

/// An ellipsoid of dimension n with an interior.
Ellipsoid aux_proper(oracle::Random &rnd, int64_t n) {
    const Tensor A = rnd.matrix(n, n) + Tensor::eye(n);
    return {rnd.point(n), A.matmul(A.matrix_transpose()) + Tensor::eye(n) * 0.1};
}

void aux_cases(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 3}) {
        const Ellipsoid E1 = aux_proper(rnd, n), E2 = aux_proper(rnd, n), E3 = aux_proper(rnd, n);
        const std::vector<Json> two{aux_wire(E1), aux_wire(E2)};
        aux_held("union", E1.unite(E2), two);
        aux_held("union of three", E1.unite({E2, E3}), {two[0], two[1], aux_wire(E3)});
        aux_held("hull", E1.convex_hull(E2), two);
        aux_held("enclosure", E1.enclose(E2), two);
        // zonotopes with more generators, and as many
        for (const int64_t m : {n, n + 3}) {
            const Zonotope Z(rnd.point(n), rnd.matrix(m, n) + Tensor::eye(m).slice(1, 0, n));
            const Json S = Json::object()
                               .set("c", lean::wire_scalars(Z.center().data()))
                               .set("G", oracle::rows_of(Z.generators()));
            for (const std::string method : {"outer:norm_bnd", "outer:norm", "outer:exact"}) {
                aux_held("zonotope, " + method, Z.ellipsoid(method), {S});
            }
        }
        // a capsule, and a ball
        const Tensor c = rnd.point(n), g = rnd.point(n), ball = Tensor::eye(n) * 0.25;
        aux_held("capsule", Capsule(c, g, 0.5).ellipsoid("outer"),
                 {aux_wire(Ellipsoid(c + g, ball)), aux_wire(Ellipsoid(c - g, ball))});
        aux_held("ball", Capsule(c, g * 0.0, 0.5).ellipsoid(), {aux_wire(Ellipsoid(c, ball))});
    }
}

/// Whether the weights prove that R holds the common points, by both checks.
bool aux_meet(const Ellipsoid &R, const std::vector<Ellipsoid> &Es,
              const std::vector<MeetCut> &cuts) {
    // the weights of a grown ellipsoid, as for the result
    std::vector<double> weights = priv_meet_weights(R, Es, cuts);
    bool any = false;
    for (const double growth : {0.0, 0x1p-41, 0x1p-31, 0x1p-21}) {
        std::vector<double> w = weights;
        Json sets = Json::array(), rows = Json::array();
        for (double &v : w) {
            v *= 1.0 + growth;
        }
        for (const Ellipsoid &E : Es) {
            sets.push(aux_exact(E));
        }
        for (const MeetCut &cut : cuts) {
            rows.push(Json::object()
                          .set("a", lean::wire_scalars(cut.a))
                          .set("ends", lean::wire_scalars({cut.lo, cut.hi})));
        }
        const bool theirs = aux_ask("ellipsoid.meetHeld", {{"R", aux_exact(R)},
                                                           {"Es", sets},
                                                           {"cuts", rows},
                                                           {"weights", lean::wire_scalars(w)}});
        test::check(priv_meet_proved(R, Es, cuts, w) == theirs, "an intersection: both checks");
        any = any || theirs;
    }
    return any;
}

/// R holds the common points, a tenth of it does not.
void aux_meet_held(const std::string &what, const Ellipsoid &R, const std::vector<Ellipsoid> &Es,
                   const std::vector<MeetCut> &cuts) {
    test::check(aux_meet(R, Es, cuts), what + ": held");
    test::check(!aux_meet(Ellipsoid(R.q(), R.Q() * 0.1), Es, cuts), what + ": not by a tenth");
}

void aux_intersections(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 3}) {
        const Ellipsoid E1 = aux_proper(rnd, n);
        const Ellipsoid E2(E1.q() + rnd.point(n) * 0.3, aux_proper(rnd, n).Q());
        aux_meet_held("intersection", E1.intersect(E2, "outer"), {E1, E2}, {});
        // a halfspace beside the center
        const Tensor a = rnd.matrix(1, n);
        const double b = a.matmul(E1.q().expand_dims(-1)).item() + 0.1;
        const Ellipsoid R = E1.intersect(Polytope(a, Tensor::from_data({b}, {1})), "outer");
        aux_meet_held("halfspace", R, {E1}, {priv_meet_cut(E1, a.data(), b)});
    }
}

/// The box is proved to hold the ellipsoid, one a little smaller is not.
void aux_boxes(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 3, 4}) {
        const Ellipsoid E = aux_proper(rnd, n);
        const Zonotope Z = E.zonotope("outer:box");
        for (const double by : {1.0, 0.999}) {
            const Zonotope R(Z.center(), Z.generators() * by);
            const Json box = Json::object()
                                 .set("c", lean::wire_scalars(R.center().data()))
                                 .set("G", oracle::rows_of(R.generators()));
            const bool theirs = aux_ask("ellipsoid.heldByBox", {{"E", aux_exact(E)}, {"Z", box}});
            test::check(theirs == (by == 1.0), "the box: held");
            test::check(priv_box_proved(R, E) == theirs, "the box: both checks");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (oracle::available() && oracle::serves("ellipsoid.containsExact")) {
        // the proofs on the backend pass too, where they are off by default
        const LinProgCheckScope checked("on");
        oracle::run("ellipsoid.containsExact", aux_cases);
        oracle::run("ellipsoid.meetHeld", aux_intersections);
        oracle::run("ellipsoid.heldByBox", aux_boxes);
    }
    return test::finish("test_lean_held_by_ellipsoid");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
