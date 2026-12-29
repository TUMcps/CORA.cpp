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

// ORACLE: contSet/@ellipsoid/or.m
// ORACLE: contSet/@ellipsoid/convHull_.m
// ORACLE: contSet/@ellipsoid/enclose.m
// ORACLE: contSet/@zonotope/ellipsoid.m
// ORACLE: contSet/@capsule/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"
#include "verdict_testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the oracle proves that E holds the set S on the wire.
bool aux_proved(const Ellipsoid &E, const Json &S) {
    const Json wire = Json::object()
                          .set("n", Json(E.dim()))
                          .set("Q", oracle::rows_of(E.Q()))
                          .set("q", lean::wire_scalars(E.q().data()));
    return oracle::verdict("ellipsoid.containsExact", {{"E", wire}, {"S", S}}, 0.0);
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

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (oracle::available() && oracle::serves("ellipsoid.containsExact")) {
        // the proofs on the backend pass too, where they are off by default
        const LinProgCheckScope checked("on");
        oracle::run("ellipsoid.containsExact", aux_cases);
    }
    return test::finish("test_lean_held_by_ellipsoid");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
