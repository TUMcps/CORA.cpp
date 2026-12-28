// test_lean_ellipsoid - the operations of Ellipsoid that the CORALean oracle serves
//
// Bit for bit: center (the stored q), cartProd with a point (exact: Q padded with zero rows and
// columns, q extended), and the Booleans isFullDim and isBigger on well-conditioned ellipsoids,
// where CORA's rank and eigenvalue tests and CORALean's certified Cholesky checks agree (CORA's
// tolerances 100 eps and 1e-6 do not enter, and CORA's shortcut for dimension 1 is not taken;
// docs/cora-differences.md). The interval is the center plus and minus the root of the diagonal of
// Q: at nearest the oracle's root is the machine's, as CORA.cpp's. The rest of the batch has no
// oracle op: ellipsoid-ellipsoid cartProd, contains, and, enclose, enclosePoints, generators,
// intersectStrip, ellipsoidNorm, isBadDir.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// ORACLE: contSet/@ellipsoid/center.m
// ORACLE: contSet/@ellipsoid/isBounded.m
// ORACLE: contSet/@ellipsoid/reduce.m
// ORACLE: contSet/@ellipsoid/cartProd_.m
// ORACLE: contSet/@ellipsoid/isFullDim.m
// ORACLE: contSet/@ellipsoid/isBigger.m
// ORACLE: contSet/@ellipsoid/origin.m
// ORACLE: contSet/@ellipsoid/project.m
// ORACLE: contSet/@ellipsoid/lift_.m
// ORACLE: contSet/@ellipsoid/isequal.m
// ORACLE: contSet/@ellipsoid/interval.m
// ORACLE: contSet/@ellipsoid/mtimes.m
// ORACLE: contSet/@ellipsoid/plus.m
// ORACLE: contSet/@ellipsoid/private/priv_plusEllipsoid.m
// ORACLE: contSet/@ellipsoid/vertices_.m
// ORACLE: contSet/@contSet/cartProd.m
// ORACLE: contSet/@contSet/cartProd_.m
// ORACLE: contSet/@contSet/isequal.m
// ORACLE: contSet/@contSet/origin.m
// ORACLE: contSet/@contSet/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/oracle/ellipsoid.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "oracle_testing.h"
#include "sets/ellipsoid/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random positive definite ellipsoid of n dimensions: Q = A A' + I/2 (symmetric to the bit)
/// and a normal center.
Ellipsoid aux_ellipsoid(oracle::Random &rnd, int64_t n, double shrink = 1.0) {
    const Tensor A = rnd.matrix(n, n);
    const Tensor Q = (A.matmul(A.matrix_transpose()) + A.eye_like(n) * 0.5) * shrink;
    return {rnd.vector(n).squeeze(-1), (Q + Q.matrix_transpose()) * 0.5};
}

/// A degenerate ellipsoid of rank n - 1: Q = A A' with A of n x (n - 1).
Ellipsoid aux_flat_ellipsoid(oracle::Random &rnd, int64_t n) {
    const Tensor A = rnd.matrix(n, n - 1);
    const Tensor Q = A.matmul(A.matrix_transpose());
    return {rnd.vector(n).squeeze(-1), (Q + Q.matrix_transpose()) * 0.5};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // the interval enclosure of the ellipsoid, then CORA's M E
    oracle::run("ellipsoid.interval", [](oracle::Random &rnd) {
        for (const int64_t n : {2, 3, 5}) {
            const Ellipsoid E = aux_ellipsoid(rnd, n);
            oracle::check(E.interval(), lean::Ellipsoid(E).interval());
        }
    });
    oracle::run("ellipsoid.mtimesCora", [](oracle::Random &rnd) {
        for (const int64_t n : {2, 3, 5}) {
            const Ellipsoid E = aux_ellipsoid(rnd, n);
            const Tensor M = rnd.matrix(n + 1, n);
            const Ellipsoid theirs = lean::Ellipsoid(E).linear_map_cora(M).nominal();
            const Ellipsoid mine = E.linear_map(M);
            oracle::check("mtimes.Q", mine.Q(), theirs.Q());
            oracle::check("mtimes.q", mine.q(), theirs.q());
        }
    });
    // the sum: two sets with Halder's weight, a point on either side, one dimension
    oracle::run("ellipsoid.plus", [](oracle::Random &rnd) {
        const auto compare = [](const std::string &what, const Ellipsoid &A, const Ellipsoid &B,
                                double beta) {
            const Ellipsoid theirs = lean::Ellipsoid(A).plus(lean::Ellipsoid(B), beta).nominal();
            const Ellipsoid mine = A.plus(B);
            oracle::check(what + ".Q", mine.Q(), theirs.Q());
            oracle::check(what + ".q", mine.q(), theirs.q());
        };
        for (const int64_t n : {2, 3, 5, 8}) {
            const Ellipsoid A = aux_ellipsoid(rnd, n), B = aux_ellipsoid(rnd, n, 0.125);
            const Ellipsoid point(rnd.vector(n).squeeze(-1), cora::Tensor::zeros({n, n}));
            compare("sum", A, B,
                    cora::sets::priv_halder_weight(A.Q(), B.Q(), std::min(A.tol(), B.tol())));
            compare("a point second", A, point, 1.0);
            compare("a point first", point, A, 1.0);
        }
        // the radii of two intervals
        for (int k = 0; k < 8; ++k) {
            compare("one dimension", aux_ellipsoid(rnd, 1), aux_ellipsoid(rnd, 1, 3.0), 1.0);
        }
    });
    // the two ends of an ellipsoid of one dimension, the only one CORA has vertices for
    oracle::run("ellipsoid.vertices", [](oracle::Random &rnd) {
        for (int k = 0; k < 6; ++k) {
            const Ellipsoid E = aux_ellipsoid(rnd, 1);
            const lean::Reply r =
                lean::ask("ellipsoid.vertices", {{"E", lean::Ellipsoid(E)}, {"k", 60}});
            oracle::check(E.vertices().matrix_transpose(), r.get<lean::Tensor>("V"));
        }
    });
    // the center, the product with a point and the predicates next
    oracle::run("ellipsoid.center", [](oracle::Random &rnd) {
        const Ellipsoid E = aux_ellipsoid(rnd, 3);
        oracle::check(E.center(), lean::Ellipsoid(E).center());
    });
    oracle::run("ellipsoid.cartProd", [](oracle::Random &rnd) {
        const Ellipsoid E = aux_ellipsoid(rnd, 3);
        const Tensor p = rnd.vector(2).squeeze(-1);
        // the oracle's product with a point is exact: the nominal parts agree to the bit
        const Ellipsoid theirs = lean::Ellipsoid(E).cart_prod(p).nominal();
        const Ellipsoid mine = E.cart_prod(p);
        oracle::check("cartProd.Q", mine.Q(), theirs.Q());
        oracle::check("cartProd.q", mine.q(), theirs.q());
    });
    oracle::run("ellipsoid.isFullDim", [](oracle::Random &rnd) {
        const Ellipsoid E = aux_ellipsoid(rnd, 3), flat = aux_flat_ellipsoid(rnd, 3);
        oracle::check(E.is_full_dim(), lean::Ellipsoid(E).is_full_dim());
        oracle::check(flat.is_full_dim(), lean::Ellipsoid(flat).is_full_dim());
        // checked: CORALean's Cholesky check bit for bit, over sizes and scales
        const LinProgCheckScope checked("on");
        for (const int64_t n : {1, 2, 4, 7}) {
            for (const int exponent : {-40, 0, 40}) {
                const Ellipsoid F = aux_ellipsoid(rnd, n, std::ldexp(1.0, exponent));
                oracle::check(F.is_full_dim(), lean::Ellipsoid(F).is_full_dim());
                if (n > 1) {
                    const Ellipsoid G = aux_flat_ellipsoid(rnd, n);
                    oracle::check(G.is_full_dim(), lean::Ellipsoid(G).is_full_dim());
                }
            }
        }
    });
    // always bounded, and reduce returns the set
    oracle::run("ellipsoid.isBounded", [](oracle::Random &rnd) {
        const Ellipsoid E = aux_ellipsoid(rnd, 3);
        oracle::check(E.is_bounded(), lean::Ellipsoid(E).is_bounded());
    });
    oracle::run("ellipsoid.reduce", [](oracle::Random &rnd) {
        const Ellipsoid E = aux_ellipsoid(rnd, 3);
        const Ellipsoid theirs = lean::Ellipsoid(E).reduce(2).nominal();
        const Ellipsoid mine = E.reduce(2).as<Ellipsoid>();
        oracle::check("reduce.Q", mine.Q(), theirs.Q());
        oracle::check("reduce.q", mine.q(), theirs.q());
    });
    oracle::run("ellipsoid.isBigger", [](oracle::Random &rnd) {
        const Ellipsoid E = aux_ellipsoid(rnd, 3);
        // a third of the shape is inside, and E is not inside it
        const Ellipsoid small(rnd.vector(3).squeeze(-1), E.Q() * (1.0 / 3.0));
        oracle::check(E.is_bigger(small), lean::Ellipsoid(E).is_bigger(lean::Ellipsoid(small)));
        oracle::check(small.is_bigger(E), lean::Ellipsoid(small).is_bigger(lean::Ellipsoid(E)));
        // in dimension 1 CORA.cpp compares (CORA does not)
        const Ellipsoid one(Tensor({{1.0}})), four(Tensor({{4.0}}));
        // checked: CORALean's answer bit for bit, also near and at equality
        const LinProgCheckScope checked("on");
        for (const int64_t n : {1, 3, 6}) {
            const Ellipsoid F = aux_ellipsoid(rnd, n);
            for (const double factor : {0.5, 1.0 - 1e-12, 1.0, 1.0 + 1e-12, 2.0}) {
                const Ellipsoid G(F.q(), F.Q() * factor);
                oracle::check(F.is_bigger(G), lean::Ellipsoid(F).is_bigger(lean::Ellipsoid(G)));
            }
        }
        oracle::check(one.is_bigger(four), lean::Ellipsoid(one).is_bigger(lean::Ellipsoid(four)));
        oracle::check(four.is_bigger(one), lean::Ellipsoid(four).is_bigger(lean::Ellipsoid(one)));
    });
    // the origin, the projection, the permutation and the equality: exact in the oracle too
    oracle::run("ellipsoid.origin", [](oracle::Random &) {
        const Ellipsoid theirs = lean::Ellipsoid::origin(3).nominal();
        oracle::check("origin.Q", Ellipsoid::origin(3).Q(), theirs.Q());
        oracle::check("origin.q", Ellipsoid::origin(3).q(), theirs.q());
    });
    oracle::run("ellipsoid.project", [](oracle::Random &rnd) {
        const Ellipsoid E = aux_ellipsoid(rnd, 3);
        const Ellipsoid theirs = lean::Ellipsoid(E).project({2, 0}).nominal();
        const Ellipsoid mine = E.project({2, 0}).as<Ellipsoid>();
        oracle::check("project.Q", mine.Q(), theirs.Q());
        oracle::check("project.q", mine.q(), theirs.q());
    });
    // the permutation and the equality
    oracle::run("ellipsoid.lift", [](oracle::Random &rnd) {
        const Ellipsoid E = aux_ellipsoid(rnd, 3);
        const Ellipsoid theirs = lean::Ellipsoid(E).lift(3, {1, 2, 0}).nominal();
        const Ellipsoid mine = E.lift(3, {1, 2, 0});
        oracle::check("lift.Q", mine.Q(), theirs.Q());
        oracle::check("lift.q", mine.q(), theirs.q());
    });
    oracle::run("ellipsoid.isequal", [](oracle::Random &rnd) {
        const Ellipsoid E = aux_ellipsoid(rnd, 3), other = aux_ellipsoid(rnd, 3);
        oracle::check(E.isequal(E, 0.0), lean::Ellipsoid(E).isequal(E));
        oracle::check(E.isequal(other, 0.0), lean::Ellipsoid(E).isequal(other));
    });
    return test::finish("lean ellipsoid");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
