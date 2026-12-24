// test_lean_polytope_row_bounds - set containment and apartness by rows, bit for bit with CORALean
//
// Specification::check of halfspaces against a zonotope, a polynomial zonotope and an interval, the
// offsets at the support of the set along each row, one unit in the last place to either side, and
// farther: the verdicts of `specification.check` at binary64, where sums are rounded outward. A
// polynomial zonotope counts as its enclosing zonotope with even generators halved (CORALean's
// zonotopeEven); the oracle's op takes [G GI], so the two agree where all exponents are odd, and
// where halving and shift are exact (dyadic data) on the oracle's zonotope of the halved set. An
// unsafe set of several rows is also proved apart by a linear program, so CORA.cpp proves at least
// what the oracle proves.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// ORACLE: coracpp/polytope/row_bounds

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/capsule.h"
#include "cora/global/oracle/con_poly_zono.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/specification.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_level_set/poly_level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The offsets of p rows: the support of Z along the row (or the least value for an unsafe set),
/// moved by nothing, one unit in the last place or a distance.
std::vector<double> aux_offsets(const ContSet &Z, const Tensor &A, int64_t p, bool unsafe,
                                int shift) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    std::vector<double> b;
    for (int64_t i = 0; i < p; ++i) {
        const Tensor a = A.slice(-2, i, i + 1).squeeze(-2);
        const double at = unsafe ? -Z.support_function(-a).item() : Z.support_function(a).item();
        const double moved[] = {at,
                                std::nextafter(at, kInf),
                                std::nextafter(at, -kInf),
                                at + 1e-9,
                                at - 1e-9,
                                at + 1.0,
                                at - 1.0};
        b.push_back(moved[(shift + i * (shift % 3)) % 7]);
    }
    return b;
}

/// The verdict of one specification of p rows on S against the oracle's on the box or zonotope.
void aux_compare(const ContSet &S, const Zonotope &Z, const Interval *box, const Tensor &A,
                 const std::vector<double> &offsets, bool unsafe, const std::string &what,
                 int &proved, int &total) {
    const int64_t p = A.size(-2);
    const Tensor b = Tensor::from_data(offsets, {p});
    const Polytope P(A, b);
    const Specification spec = unsafe ? Specification::unsafe_set(P) : Specification::safe_set(P);
    const std::string kind = unsafe ? "unsafeSet" : "safeSet";
    const lean::Tensor LA(A), Lb(b);
    const bool theirs = box ? lean::check_specification(kind, LA, Lb, lean::Interval(*box))
                            : lean::check_specification(kind, LA, Lb, lean::Zonotope(Z));
    // no containment of a polynomial zonotope by Specification::check: the polytope answers
    const bool ours =
        !unsafe && S.class_id() == ClassId::poly_zonotope ? P.contains(S) : spec.check(S);
    proved += theirs ? 1 : 0;
    ++total;
    if (unsafe && p > 1) {
        test::check(!theirs || ours, what + ": a set proved apart is apart");
    } else {
        test::check(ours == theirs, what + ": the verdict of the rows");
    }
}

/// Whether the polytope holds a capsule or a constrained polynomial zonotope, against the oracle's
/// verdict on the set itself (no is_intersecting of these, so safe sets only).
template <class Theirs>
void aux_compare_class(const ContSet &S, const Tensor &A, const std::vector<double> &offsets,
                       const Theirs &their_set, const std::string &what, int &proved, int &total) {
    const Tensor b = Tensor::from_data(offsets, {A.size(-2)});
    const bool theirs =
        lean::check_specification("safeSet", lean::Tensor(A), lean::Tensor(b), their_set);
    proved += theirs ? 1 : 0;
    ++total;
    test::check(Polytope(A, b).contains(S) == theirs, what + ": the polytope's answer");
}

/// A polynomial zonotope with even and constant generators of dyadic numbers, and rows of dyadic
/// numbers: its halved generators and shifts are exact, so that the verdicts at, above and below
/// the support are those of the oracle's zonotope of the shifted center and halved generators.
void aux_compare_even(oracle::Random &rnd, int n, int &proved, int &total) {
    const auto dyadic = [&rnd](int64_t rows, int64_t cols) {
        std::vector<double> x;
        x.reserve(std::size_t(rows * cols));
        for (int64_t i = 0; i < rows * cols; ++i) {
            x.push_back(std::round(rnd.uniform(-8.0, 8.0)) / 8.0);
        }
        return Tensor::from_data(x, {rows, cols});
    };
    const Tensor c = dyadic(1, n).reshape(Shape{n}), G = dyadic(3, n), GI = dyadic(2, n),
                 A = dyadic(1, n);
    const PolyZonotope pz(c, G, GI, Exponents{{2, 0}, {1, 1}, {0, 0}}, {1, 2},
                          sets::detail::Verbatim{});
    const Tensor half = G.slice(0, 0, 1) * 0.5, rest = G.slice(0, 1, 2);
    const Zonotope Z(c + half.sum(0) + G.slice(0, 2, 3).sum(0),
                     Tensor::concat({half, rest, GI}, 0));
    for (const bool unsafe : {false, true}) {
        for (int shift = 0; shift < 7; ++shift) {
            aux_compare(pz, Z, nullptr, A, aux_offsets(Z, A, 1, unsafe, shift), unsafe,
                        "even polynomial zonotope " + std::to_string(shift), proved, total);
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("specification.check", [](oracle::Random &rnd) {
        // the rows round outward: the oracle's binary64
        const lean::DTypeScope binary64("binary64");
        int proved = 0, total = 0;
        for (const int n : {1, 2, 3, 6}) {
            for (const int p : {1, 3}) {
                for (int shift = 0; shift < 7; ++shift) {
                    const Interval I = rnd.box(n);
                    const Zonotope Z = rnd.zonotope(n, n + 2);
                    // the same generators, two of them dependent on factors of odd exponents
                    const Tensor &G = Z.generators();
                    const PolyZonotope pz(Z.center(), G.slice(0, 0, 2), G.slice(0, 2, n + 2),
                                          Exponents{{1, 0}, {0, 1}}, {1, 2});
                    const Tensor A = rnd.matrix(p, n);
                    for (const bool unsafe : {false, true}) {
                        const std::string at = std::to_string(n) + "D, " + std::to_string(p) +
                                               " rows, shift " + std::to_string(shift);
                        aux_compare(Z, Z, nullptr, A, aux_offsets(Z, A, p, unsafe, shift), unsafe,
                                    "zonotope " + at, proved, total);
                        aux_compare(pz, Z, nullptr, A, aux_offsets(Z, A, p, unsafe, shift), unsafe,
                                    "polynomial zonotope " + at, proved, total);
                        aux_compare(I, Z, &I, A, aux_offsets(Zonotope(I), A, p, unsafe, shift),
                                    unsafe, "interval " + at, proved, total);
                    }
                }
            }
        }
        for (const int n : {1, 2, 4}) {
            aux_compare_even(rnd, n, proved, total);
        }
        // capsules, and constrained polynomial zonotopes of dyadic numbers without even exponents
        for (const int n : {1, 2, 3, 6}) {
            for (const int p : {1, 3}) {
                for (int shift = 0; shift < 7; ++shift) {
                    // a capsule, and dependent factors bound by alpha1 = alpha2
                    const Tensor A = rnd.matrix(p, n), G = rnd.matrix(2, n);
                    const Capsule C(rnd.matrix(1, n).reshape(Shape{n}), G.slice(0, 0, 1).squeeze(0),
                                    rnd.uniform(0.0, 0.5));
                    const PolyZonotope pz(G.slice(0, 1, 2).squeeze(0), rnd.matrix(2, n),
                                          rnd.matrix(2, n), Exponents{{1, 0}, {0, 1}}, {1, 2});
                    const ConPolyZono cpz(pz, PolyLevelSet(Tensor({{1.0, -1.0}}), Tensor({0.0}),
                                                           Exponents{{1, 0}, {0, 1}}, 2));
                    const std::string at = std::to_string(n) + "D, " + std::to_string(p) +
                                           " rows, shift " + std::to_string(shift);
                    aux_compare_class(C, A, aux_offsets(C, A, p, false, shift), lean::Capsule(C),
                                      "capsule " + at, proved, total);
                    const Zonotope Z(
                        pz.center(),
                        Tensor::concat({pz.generators(), pz.independent_generators()}, 0));
                    aux_compare_class(cpz, A, aux_offsets(Z, A, p, false, shift),
                                      lean::ConPolyZono(cpz),
                                      "constrained polynomial zonotope " + at, proved, total);
                }
            }
        }
        // an equality: a box on the hyperplane x1 = 1/2 lies on it, and on no other
        const Interval flat(Tensor({0.5, 0.0}), Tensor({0.5, 1.0}));
        for (const double at : {0.25, 0.5, 0.75}) {
            const Polytope P(Tensor({{0.0, 1.0}}), Tensor::from_data({2.0}, {1}),
                             Tensor({{1.0, 0.0}}), Tensor::from_data({at}, {1}));
            oracle::check(P.contains(flat), lean::Polytope(P).contains(flat));
        }
        test::check(proved > 0 && proved < total, "the oracle proves some cases and not others");
    });
    return test::finish("lean polytope row_bounds");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
