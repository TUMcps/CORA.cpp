// test_lean_polytope_isequal_rows - isequal and less_equal of polytopes against CORALean
//
// The verdict on two halfspace polytopes, decided by their rows and certified programs, is that of
// CORALean's LinProg.equalCertified and containedCertified; true at the tolerance 0 is a proof
// (equalCertified_exact, containedCertified_subset).
//
// See also: Polytope::isequal, Polytope::less_equal, verdict_testing.h

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polytope/isequal.m [one-sided]
// ORACLE: contSet/@polytope/le.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "testing.h"
#include "verdict_testing.h"

#include <cmath>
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

/// Both verdicts of the pair, in both orders, at the tolerance.
void aux_compare(const std::string &what, const Polytope &P, const Polytope &S, double tol) {
    // the proof on the backend pass too, where it is off by default
    const LinProgCheckScope checked("on");
    const bool equal = P.isequal(S, tol);
    test::check(equal == oracle::verdict("polytope.isequalRows",
                                         {{"P", oracle::rows_of(P)}, {"S", oracle::rows_of(S)}},
                                         tol),
                what + ": isequal");
    (equal ? count_true : count_false) += 1;
    // a distance is no matter of the rows alone
    if (distance_beyond_rounding(tol) > 0) {
        return;
    }
    for (const bool swapped : {false, true}) {
        const Polytope &inner = swapped ? S : P, &outer = swapped ? P : S;
        const bool inside = inner.less_equal(outer, tol);
        test::check(inside == oracle::verdict(
                                  "polytope.containsRows",
                                  {{"S", oracle::rows_of(outer)}, {"P", oracle::rows_of(inner)}},
                                  tol),
                    what + ": less_equal");
        test::check(inside == outer.contains(inner, "exact", tol), what + ": contains");
        (inside ? count_true : count_false) += 1;
    }
}

void aux_all_tolerances(const std::string &what, const Polytope &P, const Polytope &S) {
    for (const double tol : {0.0, resolve_tol(std::nullopt, P.A().dtype()), 1e-6}) {
        aux_compare(what + " at " + std::to_string(tol), P, S, tol);
    }
}

/// The box |x_i| <= 1 cut by k random rows.
Polytope aux_random(oracle::Random &rnd, int64_t n, int64_t k) {
    const Tensor eye = Tensor::eye(n);
    std::vector<double> b(std::size_t(k), 0.0);
    for (double &x : b) {
        x = rnd.uniform(0.2, 2.0);
    }
    return {Tensor::concat({eye, eye * -1.0, rnd.matrix(k, n)}, 0),
            Tensor::concat({Tensor::ones({2 * n}), Tensor::from_data(b, {k})}, 0)};
}

/// A set against itself with other rows, against a part of it and against a set apart from it.
void aux_bounded(oracle::Random &rnd, int64_t n) {
    const std::string at = std::to_string(n) + "D";
    const Polytope P = aux_random(rnd, n, 3);
    aux_all_tolerances(at + " itself", P, P);
    aux_all_tolerances(at + " scaled rows", P, Polytope(P.A() * 4.0, P.b() * 4.0));
    aux_all_tolerances(at + " rounded rows", P, P.normalize_constraints("A"));
    // a redundant row, a row that cuts, offsets that differ by little
    const Tensor row = Tensor::ones({1, n});
    aux_all_tolerances(at + " a redundant row", P,
                       Polytope(Tensor::concat({P.A(), row}, 0),
                                Tensor::concat({P.b(), Tensor::ones({1}) * double(n)}, 0)));
    aux_all_tolerances(
        at + " a cut", P,
        Polytope(Tensor::concat({P.A(), row}, 0), Tensor::concat({P.b(), Tensor::zeros({1})}, 0)));
    for (const double by : {1e-15, 1e-9, 1e-3}) {
        aux_all_tolerances(at + " moved offsets", P, Polytope(P.A(), P.b() + by));
    }
    aux_all_tolerances(
        at + " apart", P,
        Polytope(P.A(), P.b() + P.A().matmul(row.matrix_transpose() * 9.0).squeeze(-1)));
    aux_all_tolerances(at + " another", P, aux_random(rnd, n, 2));
}

/// Unbounded and flat sets, equalities against pairs of rows, and empty sets.
void aux_special(oracle::Random &rnd) {
    const Tensor a = rnd.matrix(1, 3), none = Tensor::zeros({0, 3}), no_b = Tensor::zeros({0});
    const Tensor one = Tensor::ones({1});
    const Polytope half(a, one), turned(a * 3.0, one * 3.0), plane(none, no_b, a, one);
    aux_all_tolerances("a halfspace", half, turned);
    aux_all_tolerances("a halfspace, unit row", half, half.normalize_constraints("A"));
    aux_all_tolerances("a halfspace and its plane", half, plane);
    aux_all_tolerances(
        "a plane as two rows", plane,
        Polytope(Tensor::concat({a, a * -1.0}, 0), Tensor::concat({one, one * -1.0}, 0)));
    const Polytope empty(Tensor({{1.0, 0.0, 0.0}, {-1.0, 0.0, 0.0}}), Tensor({-1.0, -1.0}));
    aux_all_tolerances("the empty set", empty, half);
    aux_all_tolerances("two empty sets", empty,
                       Polytope(Tensor({{0.0, 1.0, 0.0}, {0.0, -1.0, 0.0}}), Tensor({-1.0, 0.5})));
    // a row that is no constraint
    aux_all_tolerances(
        "an infinite offset", half,
        Polytope(Tensor::concat({a, a * 2.0}, 0), Tensor::concat({one, one * INFINITY}, 0)));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("polytope.isequalRows")) {
        return test::finish("lean polytope isequal rows");
    }
    oracle::run("polytope.isequalRows", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 3, 4}) {
            aux_bounded(rnd, n);
        }
        aux_special(rnd);
    });
    test::check(count_true > 50 && count_false > 50, "both verdicts occur");
    return test::finish("lean polytope isequal rows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
