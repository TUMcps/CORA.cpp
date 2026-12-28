// test_lean_con_zonotope - the operations of ConZonotope that the CORALean oracle serves
//
// Bit for bit where CORALean builds the same set: and, cartProd, compact, conIntersect (and
// isBounded as a Boolean); empty is an inequality row, so only its emptiness is compared. The hull
// has CORALean's center, generators and rows; where CORALean keeps an inequality a x <= b, CORA has
// the equality a x + s = b - 1 with a slack factor s, the same on the unit box. The ops CORALean
// builds in another form are in test_lean_con_zonotope_enclosure.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// ORACLE: contSet/@conZonotope/and_.m
// ORACLE: contSet/@polytope/and_.m
// ORACLE: contSet/@conZonotope/cartProd_.m
// ORACLE: contSet/@conZonotope/compact_.m
// ORACLE: contSet/@conZonotope/conIntersect.m
// ORACLE: contSet/@conZonotope/convHull_.m
// ORACLE: contSet/@conZonotope/isBounded.m
// ORACLE: contSet/@zonotope/conZonotope.m
// ORACLE: contSet/@interval/conZonotope.m
// ORACLE: contSet/@contSet/cartProd.m
// ORACLE: contSet/@contSet/cartProd_.m
// ORACLE: contSet/@contSet/compact.m
// ORACLE: contSet/@contSet/compact_.m
// ORACLE: contSet/@contSet/conZonotope.m
// ORACLE: contSet/@contSet/empty.m
// ORACLE: contSet/@conZonotope/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdint>

using namespace cora;
using namespace cora::sets;


namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The public intersection with P is CORALean's, both none or the same set.
void aux_check_polytope(const ConZonotope &a, const Polytope &P, const char *what) {
    const ConZonotope mine = a.intersect(P);
    const auto theirs = lean::ConZonotope(a).intersect_factors(P);
    test::check(theirs.has_value() == (mine.nr_generators() > 0), what);
    if (theirs) {
        oracle::check(mine, *theirs);
    }
}

/// The rows [from, to) of a matrix.
Tensor aux_rows(const Tensor &T, int64_t from, int64_t to) { return T.slice(0, from, to); }

/// The hull of a and b by "exact:Raghuraman", row by row.
void aux_check_hull(const ConZonotope &a, const ConZonotope &b) {
    const ConZonotope mine = a.convex_hull(b);
    const lean::ConZonotope theirs = lean::ConZonotope(a).convex_hull(b);
    const auto [A, d] = theirs.inequalities();
    const Tensor b_ineq = d.squeeze(-1);
    const int64_t m1 = a.nr_generators(), m2 = b.nr_generators(), h = m1 + m2 + 1;
    const int64_t p1 = a.A().shape()[0], p2 = b.A().shape()[0], s = 2 * (m1 + m2);
    // the center and the generators, those of the slack factors 0
    const ConZonotope their = theirs.nominal();
    oracle::check("hull.c", mine.c(), their.c());
    oracle::check("hull.G", aux_rows(mine.generators(), 0, h), their.generators());
    const Tensor rest = aux_rows(mine.generators(), h, h + s);
    oracle::check("hull.G slack", rest, rest.zeros_like());
    // the rows [from, to) of mine against those of theirs from `at` on, the slack factors left out
    const Tensor rows = mine.A().matrix_transpose();
    const auto factors = [&](int64_t from, int64_t to) {
        return aux_rows(aux_rows(rows, 0, h).matrix_transpose(), from, to);
    };
    const auto equality = [&](int64_t from, int64_t to, int64_t at) {
        oracle::check("hull.A", factors(from, to), aux_rows(A, at, at + to - from));
        oracle::check("hull.b", aux_rows(mine.b(), from, to), aux_rows(b_ineq, at, at + to - from));
        // the second of the two inequalities of an equality
        const int64_t second = at + to - from;
        oracle::check("hull.-A", -factors(from, to) + 0.0, aux_rows(A, second, second + to - from));
        oracle::check("hull.-b", -aux_rows(mine.b(), from, to) + 0.0,
                      aux_rows(b_ineq, second, second + to - from));
    };
    const auto slack = [&](int64_t from, int64_t to, int64_t at) {
        oracle::check("hull.C", factors(from, to) + 0.0, aux_rows(A, at, at + to - from));
        oracle::check("hull.d", aux_rows(mine.b(), from, to),
                      aux_rows(b_ineq, at, at + to - from) - 1.0);
    };
    // CORALean has the box and the constraints of a, then those of b; CORA the constraints first
    const int64_t p = p1 + p2, second = 2 * m1 + 2 * p1;
    equality(0, p1, 2 * m1);
    equality(p1, p, second + 2 * m2);
    slack(p, p + 2 * m1, 0);
    slack(p + 2 * m1, p + s, second);
    // each row of a slack factor has its own
    const Tensor own = aux_rows(aux_rows(rows, h, h + s).matrix_transpose(), p, p + s);
    oracle::check("hull.slack", own, own.eye_like());
    test::check(A.shape()[0] == s + 2 * p && mine.A().shape()[0] == p + s, "hull: all rows");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("conZonotope.and", [](oracle::Random &rnd) {
        const ConZonotope a = rnd.con_zonotope(3, 5, 2), b = rnd.con_zonotope(3, 4, 1);
        const ConZonotope mine = a.intersect(b);
        const lean::ConZonotope theirs = lean::ConZonotope(a).intersect(b);
        // CORALean keeps the constraints as equalities, the points' agreement as two inequalities
        const ConZonotope their = theirs.nominal();
        const auto [A, b_ineq] = theirs.inequalities();
        const int64_t pe = their.A().shape()[0], n = mine.dim();
        oracle::check("and.c", mine.c().expand_dims(-1), their.c().expand_dims(-1));
        oracle::check("and.G", mine.generators().matrix_transpose(),
                      their.generators().matrix_transpose());
        oracle::check("and.Ae", aux_rows(mine.A(), 0, pe), their.A());
        oracle::check("and.be", aux_rows(mine.b(), 0, pe), their.b());
        oracle::check("and.A", aux_rows(mine.A(), pe, pe + n), aux_rows(A, 0, n));
        oracle::check("and.b", aux_rows(mine.b(), pe, pe + n), aux_rows(b_ineq, 0, n).squeeze(-1));
        oracle::check("and.-A", -aux_rows(mine.A(), pe, pe + n), aux_rows(A, n, 2 * n));
        oracle::check("and.-b", -aux_rows(mine.b(), pe, pe + n),
                      aux_rows(b_ineq, n, 2 * n).squeeze(-1));
    });
    // a polytope: a factor per inequality, the equalities first
    oracle::run("conZonotope.intersectHPolytopeFactors", [](oracle::Random &rnd) {
        const ConZonotope a = rnd.con_zonotope(3, 5, 2);
        const Tensor A = rnd.matrix(2, 3), Ae = rnd.matrix(1, 3), c = a.c().expand_dims(-1);
        const Tensor b = A.matmul(c).squeeze(-1) + rnd.matrix(2, 1).squeeze(-1) * 0.25;
        const Tensor be = Ae.matmul(c).squeeze(-1);
        aux_check_polytope(a, Polytope(A.slice(0, 0, 1), b.slice(0, 0, 1)), "one halfspace");
        aux_check_polytope(a, Polytope(A, b), "two halfspaces");
        aux_check_polytope(a, Polytope(A, b, Ae, be), "an equality first");
        aux_check_polytope(a, Polytope(A, b - 100.0), "beyond the halfspaces");
        aux_check_polytope(a, Polytope(A.slice(0, 0, 0), b.slice(0, 0, 0), Ae, be),
                           "an equality alone");
    });
    // the product stacks both sets
    oracle::run("conZonotope.cartProd", [](oracle::Random &rnd) {
        const ConZonotope a = rnd.con_zonotope(3, 5, 2), b = rnd.con_zonotope(2, 4, 1);
        oracle::check(a.cart_prod(b), lean::ConZonotope(a).cart_prod(b));
    });
    // constrained intersection
    oracle::run("conZonotope.conIntersect", [](oracle::Random &rnd) {
        const ConZonotope a = rnd.con_zonotope(3, 5, 2), b = rnd.con_zonotope(2, 4, 1);
        const Tensor R = rnd.matrix(2, 3);
        oracle::check(a.con_intersect(b, R), lean::ConZonotope(a).con_intersect(b, R));
    });
    oracle::run("conZonotope.compact", [](oracle::Random &rnd) {
        const ConZonotope a = rnd.con_zonotope(3, 5, 2);
        oracle::check(a.compact(), lean::ConZonotope(a).compact());
    });
    // CORALean's empty set is an inequality row: only the emptiness is compared
    oracle::run("conZonotope.empty", [](oracle::Random &) {
        const ConZonotope mine = ConZonotope::empty(3);
        const lean::ConZonotope theirs = lean::ConZonotope::empty(3);
        test::check(theirs.nominal().dim() == 3 && mine.dim() == 3, "empty: the dimension");
        test::check(mine.interval().is_empty(), "empty: CORA.cpp's set is empty");
    });
    oracle::run("conZonotope.isBounded", [](oracle::Random &rnd) {
        const ConZonotope a = rnd.con_zonotope(3, 5, 2);
        oracle::check(a.is_bounded(), lean::ConZonotope(a).is_bounded());
    });
    oracle::run("zonotope.conZonotope", [](oracle::Random &rnd) {
        const Zonotope Z = rnd.zonotope(3, 4);
        oracle::check(ConZonotope(Z), lean::ConZonotope::from_zonotope(lean::Zonotope(Z)));
    });
    oracle::run("interval.conZonotope", [](oracle::Random &rnd) {
        const Interval I = rnd.box(3);
        oracle::check(ConZonotope(I), lean::ConZonotope::from_interval(lean::Interval(I)));
    });
    // a halfspace that touches the box of the factors in a face
    oracle::run("conZonotope.intersectHPolytopeFactors", [](oracle::Random &) {
        const ConZonotope a(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
        aux_check_polytope(a, Polytope(Tensor({{1.0, 0.0}}), Tensor({-1.0})), "touching");
    });
    oracle::run("conZonotope.convHull", [](oracle::Random &rnd) {
        aux_check_hull(rnd.con_zonotope(3, 5, 2), rnd.con_zonotope(3, 4, 1));
        aux_check_hull(rnd.con_zonotope(2, 3, 0), rnd.con_zonotope(2, 2, 1));
        aux_check_hull(rnd.con_zonotope(1, 2, 1), rnd.con_zonotope(1, 1, 0));
    });
    return test::finish("lean con zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
