// test_lean_ellipsoid_conversions - an ellipsoid as a polynomial zonotope against CORALean
//
// con_poly_zono puts a column of a certified factor of Q on each factor, with the constraint of the
// sphere (CORALean's Ellipsoid.conPolyZono, whose set holds the ellipsoid): full-dimensional
// ellipsoids, flat ones, points, and shape matrices whose factor is not certified, which give the
// set of the box. poly_zonotope scales the left singular vectors of Q by the roots of its singular
// values and maps the Taylor models of the unit ball in spherical coordinates; the decomposition of
// Q (the tensor backends' svd) is an input of both sides (polyZonotopeCora). Every other operation
// is compared bit for bit at nearest, the identifiers of the polynomial zonotope up to a renaming.
// poly_zonotope is tried in one and two dimensions: the order-10 products of three variables take
// the oracle minutes.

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
#include <cmath>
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
            // a flat one, of rank 1, and a point
            const Tensor a = rnd.matrix(n, 1), Q = a.matmul(a.matrix_transpose());
            for (const Tensor &flat : {Q, Q * 0.0}) {
                const Ellipsoid F(rnd.point(n), flat);
                oracle::check(F.con_poly_zono(), lean::ConPolyZono::from_ellipsoid(F));
            }
        }
    });
    // a flat ellipsoid with axes of very different lengths: the factor is not certified
    oracle::run("ellipsoid.conPolyZono", [](oracle::Random &rnd) {
        // a a' of a = (0.45570, 3.8884e-9), rounded
        const double off = std::ldexp(8568616374231522.0, -82);
        const Tensor Q = Tensor::from_data(
            {std::ldexp(7481637232812393.0, -55), off, off, std::ldexp(4906759328475827.0, -108)},
            {2, 2});
        const Ellipsoid E(rnd.point(2), Q);
        const ConPolyZono box = E.con_poly_zono();
        test::check(box.A().shape()[0] == 0, "the box has no constraint");
        oracle::check(box, lean::ConPolyZono::from_ellipsoid(E));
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
