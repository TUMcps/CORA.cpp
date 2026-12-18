// test_lean_ellipsoid_conversions - an ellipsoid as a polynomial zonotope against CORALean
//
// con_poly_zono and poly_zonotope scale the left singular vectors of Q by the roots of its singular
// values; con_poly_zono puts one generator on each factor with the constraint of the sphere,
// poly_zonotope maps the Taylor models of the unit ball in spherical coordinates. CORALean's
// conPolyZonoCora and polyZonotopeCora run the same operations in the same order. The singular
// value decomposition of Q (the tensor backends' svd) is an input of both sides; every other
// operation is compared bit for bit at nearest, the identifiers of the polynomial zonotope up to a
// renaming. poly_zonotope is tried in one and two dimensions: the order-10 products of three
// variables take the oracle minutes.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@ellipsoid/conPolyZono.m
// ORACLE: contSet/@ellipsoid/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_poly_zono.h"
#include "cora/global/oracle/ellipsoid.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <array>
#include <cstdint>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random positive definite ellipsoid of n dimensions: Q = A A' + I/2 (symmetric to the bit)
/// and a normal center.
Ellipsoid aux_ellipsoid(oracle::Random &rnd, int64_t n) {
    const Tensor A = rnd.matrix(n, n);
    const Tensor Q = A.matmul(A.matrix_transpose()) + A.eye_like(n) * 0.5;
    return {rnd.vector(n).squeeze(-1), (Q + Q.matrix_transpose()) * 0.5};
}

/// The oracle's reply to the conversion `op` of E, from CORA.cpp's decomposition of Q.
lean::Reply aux_ask(const char *op, const Ellipsoid &E) {
    const std::array<Tensor, 3> usv = E.Q().svd();
    return lean::ask(
        op, {{"E", lean::Ellipsoid(E)}, {"U", lean::Tensor(usv[0])}, {"s", lean::Tensor(usv[1])}});
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // the generators on factors of their own and the constraint of the sphere
    oracle::run("ellipsoid.conPolyZono", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 3, 5}) {
            const Ellipsoid E = aux_ellipsoid(rnd, n);
            oracle::check(E.con_poly_zono(), lean::ConPolyZono::from_ellipsoid(E));
        }
    });
    // the Taylor models of the unit ball mapped by the generators, in one and two dimensions
    oracle::run("ellipsoid.polyZonotope", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2}) {
            const Ellipsoid E = aux_ellipsoid(rnd, n);
            oracle::check_renamed(
                E.poly_zonotope(),
                aux_ask("ellipsoid.polyZonotope", E).get<lean::PolyZonotope>("P"));
        }
    });
    return test::finish("lean ellipsoid conversions");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
