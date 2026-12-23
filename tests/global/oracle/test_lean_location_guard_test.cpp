// test_lean_location_guard_test - the guard test of a location against the oracle
//
// priv_meets of a polytope with a zonotope, a zonotope bundle and a polynomial zonotope is the
// negation of the oracle's polytope.isIntersecting (CORALean's IsDisjoint at nearest) with the
// zonotope, the bundle and the zonotope that encloses the polynomial zonotope: random sets against
// random inequalities and equalities, near and far, and sets that touch a row exactly.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/location/guard_test

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A polytope of m inequalities and me equalities in R^n with offsets up to `spread`.
Polytope aux_polytope(oracle::Random &rnd, int64_t n, int64_t m, int64_t me, double spread) {
    std::vector<double> b, be;
    for (int64_t i = 0; i < m; ++i) {
        b.push_back(rnd.uniform(-spread, spread));
    }
    for (int64_t i = 0; i < me; ++i) {
        be.push_back(rnd.uniform(-spread, spread));
    }
    const Tensor A = rnd.matrix(m, n), Ae = rnd.matrix(me, n);
    return {A, Tensor::from_data(b, {m}), Ae, Tensor::from_data(be, {me})};
}

/// The guard test of P and the zonotope or bundle S against the oracle's, key "Z" or "zB".
void aux_compare(const std::string &what, const Polytope &P, const Set &S) {
    const lean::Reply r =
        S.is<ZonoBundle>()
            ? lean::ask("polytope.isIntersecting",
                        {{"P", lean::Polytope(P)}, {"zB", lean::ZonoBundle(S.as<ZonoBundle>())}})
            : lean::ask(
                  "polytope.isIntersecting",
                  {{"P", lean::Polytope(P)}, {"Z", lean::Zonotope(priv_zonotopes(S).front())}});
    oracle::check(what, priv_meets(P, S), r.proved_disjoint());
}

/// A zonotope in R^n of h generators about a point of size `spread`.
Zonotope aux_zonotope(oracle::Random &rnd, int64_t n, int64_t h, double spread) {
    return {rnd.point(n) * spread, rnd.matrix(h, n) * 0.3};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("polytope.isIntersecting", [](oracle::Random &rnd) {
        for (int k = 0; k < 20; ++k) {
            const std::string at = " " + std::to_string(k);
            const Polytope P = aux_polytope(rnd, 3, 1 + k % 3, k % 4 == 0 ? 1 : 0, 2.0);
            const Zonotope Z1 = aux_zonotope(rnd, 3, 4, 1.0), Z2 = aux_zonotope(rnd, 3, 3, 1.0);
            aux_compare("zonotope" + at, P, Z1);
            aux_compare("bundle" + at, P, ZonoBundle({Z1, Z2}));
            aux_compare("polynomial zonotope" + at, P, PolyZonotope(Z1));
        }
        // touching a row: x <= -1 and x >= 1 against the unit box, x == 1 and x == 1.5
        const Zonotope box(Tensor::from_data({0, 0}, {2}), Tensor::from_data({1, 0, 0, 1}, {2, 2}));
        const Tensor none = Tensor::zeros({0, 2}), no = Tensor::zeros({0});
        for (const double b : {-1.0, -1.0000000001, 0.0}) {
            aux_compare("face " + std::to_string(b),
                        Polytope(Tensor::from_data({1, 0}, {1, 2}), Tensor::from_data({b}, {1})),
                        box);
        }
        for (const double b : {1.0, -1.0, 1.5, -1.5}) {
            aux_compare(
                "plane " + std::to_string(b),
                Polytope(none, no, Tensor::from_data({1, 0}, {1, 2}), Tensor::from_data({b}, {1})),
                box);
        }
    });
    return test::finish("location guard test against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
