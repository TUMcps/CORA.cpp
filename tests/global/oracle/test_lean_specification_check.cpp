// test_lean_specification_check - Specification::check against the oracle's `specification.check`
//
// The specification is the polytope A x <= b (one halfspace per row), checked against an interval
// and a zonotope. The oracle's true proves the set contained in it (safe set, invariant) or
// disjoint from it (unsafe set); false says that no proof was found, where CORA.cpp decides. A safe
// set and an unsafe halfspace are decided by their rows, so at nearest the answers are the same; so
// are those of an unsafe polytope whose rows are all parallel (random lengths of the normals). An
// unsafe polytope of several other rows is proved clear only by a separating row, while CORA.cpp is
// exact: its row test (is_intersecting "approx") is the oracle's answer, what the oracle proves
// clear is clear, and no set that CORA.cpp alone calls clear has a sampled point in the polytope.
//
// The constructor is exercised by the same runs: the verdicts agree only if it stored the type and
// the halfspaces as built.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ORACLE: specification/@specification/check.m
// ORACLE: specification/@specification/specification.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/specification.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;


namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A specification A x <= b for the set S: the offsets are the support function of S along each row
/// moved by a random amount, so that the set is inside some of the halfspaces and outside others.
std::pair<Tensor, Tensor> aux_polytope(oracle::Random &rnd, const ContSet &S, int64_t n,
                                       int64_t p) {
    const Tensor A = rnd.matrix(p, n);
    std::vector<double> b(p);
    for (int64_t i = 0; i < p; ++i) {
        b[i] =
            S.support_function(A.slice(-2, i, i + 1).squeeze(-2)).item() + rnd.uniform(-1.0, 1.0);
    }
    return {A, Tensor::from_data(b, {p})};
}

/// An unsafe polytope A x <= b near the set S: the offsets are the least values of S along the rows
/// moved by a random amount, so that some rows separate the set and others do not. With `parallel`
/// the rows are one direction times random lengths.
std::pair<Tensor, Tensor> aux_unsafe_polytope(oracle::Random &rnd, const ContSet &S, int64_t n,
                                              int64_t p, bool parallel) {
    const std::vector<double> rows = rnd.matrix(p, n).data();
    std::vector<double> A, b;
    for (int64_t i = 0; i < p; ++i) {
        const double length = parallel ? rnd.uniform(0.1, 10.0) : 1.0;
        std::vector<double> a, minus;
        for (int64_t j = 0; j < n; ++j) {
            a.push_back(length * rows[std::size_t((parallel ? 0 : i * n) + j)]);
            minus.push_back(-a.back());
        }
        A.insert(A.end(), a.begin(), a.end());
        const double least = -S.support_function(Tensor::from_data(minus, {n})).item();
        b.push_back(least + length * rnd.uniform(-1.0, 3.0));
    }
    return {Tensor::from_data(A, {p, n}), Tensor::from_data(b, {p})};
}

/// Whether one of 200 sampled points c + G f, f in [-1, 1]^m, of the zonotope lies in the polytope.
bool aux_sample_inside(oracle::Random &rnd, const Zonotope &Z, const Polytope &P) {
    const int64_t m = Z.nr_generators();
    const Tensor points = rnd.matrix(200, m).minimum(1.0).maximum(-1.0).matmul(Z.generators()) +
                          Z.center().expand_dims(0);
    return P.contains(points).tensor().max().item() == 1.0;
}

/// The verdict of an unsafe polytope of p > 1 rows on the set S (Z the same set as a zonotope)
/// against the oracle's; returns the oracle's.
bool aux_compare_unsafe(oracle::Random &rnd, const ContSet &S, const Zonotope &Z, bool box,
                        int64_t p, bool parallel) {
    const auto [A, b] = aux_unsafe_polytope(rnd, S, Z.dim(), p, parallel);
    const Polytope P(A, b);
    const lean::Tensor LA(A), Lb(b);
    const bool theirs =
        box ? lean::check_specification("unsafeSet", LA, Lb, lean::Interval(S.interval()))
            : lean::check_specification("unsafeSet", LA, Lb, lean::Zonotope(Z));
    const bool ours = Specification::unsafe_set(P).check(S);
    // the row test is the oracle's proof; parallel rows leave nothing else to decide
    const bool rows =
        !(box ? P.is_intersecting(S.interval(), "approx") : P.is_intersecting(Z, "approx"));
    oracle::check(rows, lean::Certified{theirs, theirs});
    if (parallel) {
        oracle::check(ours, lean::Certified{theirs, theirs});
    }
    test::check(!theirs || ours, "specification.check: a proved unsafe set is clear");
    test::check(!ours || !aux_sample_inside(rnd, Z, P),
                "specification.check: no point of a clear set is in the unsafe set");
    return theirs;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("specification.check", [](oracle::Random &rnd) {
        int proved = 0, total = 0;
        for (const int n : {2, 3}) {
            for (const int p : {1, 2, 3}) {
                for (int trial = 0; trial < 4; ++trial) {
                    const Interval I = rnd.box(n);
                    const Zonotope Z = rnd.zonotope(n, n + 1);
                    for (const char *kind : {"safeSet", "unsafeSet"}) {
                        for (const bool box : {true, false}) {
                            const ContSet &S = box ? static_cast<const ContSet &>(I) : Z;
                            // several unsafe rows, of random directions and all parallel
                            if (p > 1 && std::string(kind) == "unsafeSet") {
                                for (const bool parallel : {false, true}) {
                                    proved += aux_compare_unsafe(rnd, S, box ? Zonotope(I) : Z, box,
                                                                 p, parallel);
                                    ++total;
                                }
                                continue;
                            }
                            const auto [A, b] = aux_polytope(rnd, S, n, p);
                            const bool safe = std::string(kind) == "safeSet";
                            const Polytope P(A, b);
                            const Specification spec =
                                safe ? Specification::safe_set(P) : Specification::unsafe_set(P);
                            const lean::Tensor LA(A), Lb(b);
                            // the oracle proves the verdict
                            const bool theirs =
                                box ? lean::check_specification(kind, LA, Lb, lean::Interval(I))
                                    : lean::check_specification(kind, LA, Lb, lean::Zonotope(Z));
                            proved += theirs;
                            ++total;
                            oracle::check(spec.check(S), lean::Certified{theirs, theirs});
                        }
                    }
                }
            }
        }
        // two rows of an unsafe set that no single row separates from the set
        const Tensor A({{-1.0, 0.0}, {0.0, -1.0}}), b({-1.0, -1.0});
        const Zonotope across(Tensor({0.75, 0.75}), Tensor::from_data({0.75, -0.75}, {1, 2}));
        const bool apart = lean::check_specification("unsafeSet", lean::Tensor(A), lean::Tensor(b),
                                                     lean::Zonotope(across));
        oracle::check(Specification::unsafe_set(Polytope(A, b)).check(across),
                      lean::Certified{apart, apart});
        test::check(Specification::unsafe_set(Polytope(A, b)).check(across),
                    "specification.check: apart from a set of two rows");
        test::check(proved > 0 && proved < total,
                    "specification.check: the oracle proves some of the cases and not others");
    });
    return test::finish("lean specification check");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
