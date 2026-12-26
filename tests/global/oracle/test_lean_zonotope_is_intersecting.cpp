// test_lean_zonotope_is_intersecting - the exact intersection test of zonotopes against CORALean
//
// Zonotope::is_intersecting (method "exact") against zonotope.isIntersectingExact: with the norm
// and the two directions that the linear programs suggest (priv_overlap_certificate), the oracle's
// answer is CORA.cpp's, which says false only if a direction separates the sets
// (Zonotope.separates), in directed rounding. Sets apart by 0, a little and much, and boxes that
// touch. With an interval, CORA.cpp takes the zonotope around it (priv_zonotope_around): the
// oracle's interval.zonotope without its zero generators (Interval.zonotope_contains), and the
// verdict is that of the oracle for it; infinite ends are cut to the reach of Z first.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: contSet/@zonotope/isIntersecting_.m
// ORACLE: coracpp/zonotope/around_interval

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "sets/zonotope/private/priv.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using cora::Tensor;
using cora::sets::Interval;
using cora::sets::Zonotope;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Compares the public answer with the oracle's at the solver's suggestions; whether it is false.
bool aux_compare(const std::string &what, const Zonotope &Z, const Zonotope &S, double tol) {
    const bool mine = Z.is_intersecting(S, "exact", tol);
    const cora::sets::PrivOverlap c = cora::sets::priv_overlap_certificate(Z, S, tol);
    const auto direction = [&](const std::vector<double> &y) {
        const std::vector<double> v =
            y.empty() ? std::vector<double>(std::size_t(Z.dim()), 0.0) : y;
        return Tensor::from_data(v, {Z.dim(), 1});
    };
    const bool theirs = cora::lean::Zonotope(Z).is_intersecting_exact(
        cora::lean::Zonotope(S), tol, c.norm, direction(c.y1), direction(c.y2));
    test::check(theirs == mine, what + ": the oracle's answer");
    return !mine;
}

/// The public answer with the oracle's for suggestions of the test's own: the direction y1 in place
/// of the program's normal, y2 in place of the widest gap.
void aux_compare_own(const std::string &what, const Zonotope &Z, const Zonotope &S, double tol,
                     double norm, const std::vector<double> &y1, const std::vector<double> &y2) {
    const bool mine = Z.is_intersecting(S, "exact", tol);
    const bool theirs = cora::lean::Zonotope(Z).is_intersecting_exact(
        cora::lean::Zonotope(S), tol, norm, Tensor::from_data(y1, {Z.dim(), 1}),
        Tensor::from_data(y2, {Z.dim(), 1}));
    test::check(theirs == mine, what + ": the oracle's answer");
}

/// The zonotope around I against the oracle's, whose zero generators CORA.cpp leaves out.
Zonotope aux_around(const std::string &what, const Interval &I) {
    const Zonotope mine = cora::sets::priv_zonotope_around(I);
    const cora::lean::Zonotope theirs = cora::lean::Interval(I).zonotope();
    oracle::check(what + ": center", mine.center().expand_dims(-1), theirs.center());
    const std::vector<double> G = theirs.generators().gather().data(),
                              r = (I.sup() - I.inf()).data();
    std::vector<double> kept;
    for (std::size_t j = 0; j < r.size(); ++j) {
        if (r[j] > 0) {
            for (std::size_t i = 0; i < r.size(); ++i) {
                kept.push_back(G[i * r.size() + j]);
            }
        }
    }
    // the generators of CORA.cpp are its rows: the oracle's columns
    test::check(mine.generators().data() == kept, what + ": the generators");
    return mine;
}

/// The public answer for the interval I against the oracle's for the zonotope around I.
bool aux_compare_interval(const std::string &what, const Zonotope &Z, const Interval &I,
                          const Interval &bounded, double tol) {
    const bool mine = Z.is_intersecting(I, "exact", tol);
    const Zonotope S = aux_around(what, bounded);
    const cora::sets::PrivOverlap c = cora::sets::priv_overlap_certificate(Z, S, tol);
    const auto direction = [&](const std::vector<double> &y) {
        const std::vector<double> v =
            y.empty() ? std::vector<double>(std::size_t(Z.dim()), 0.0) : y;
        return Tensor::from_data(v, {Z.dim(), 1});
    };
    const bool theirs = cora::lean::Zonotope(Z).is_intersecting_exact(
        cora::lean::Zonotope(S), tol, c.norm, direction(c.y1), direction(c.y2));
    test::check(theirs == mine, what + ": the oracle's answer");
    return !mine;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("zonotope.isIntersectingExact", [](oracle::Random &rnd) {
        // the certificate rounds its sums outward: the oracle's binary64
        const cora::lean::DTypeScope binary64("binary64");
        int apart = 0;
        for (int64_t n = 1; n <= 5; ++n) {
            for (const double shift : {0.0, 4.0, 40.0}) {
                const Zonotope Z = rnd.zonotope(n, n + 1), base = rnd.zonotope(n, 2);
                const Zonotope S(base.center() + shift, base.generators());
                for (const double tol : {0.0, 1e-9}) {
                    apart += aux_compare("random " + std::to_string(n), Z, S, tol);
                }
            }
        }
        // intervals [-1, 1] and [c - 1, c + 1] that touch, and nearly touch from both sides
        for (const double c : {2.0, 2.0 + 0x1p-40, 2.0 - 0x1p-40, 3.0}) {
            const Zonotope Z(test::vec({0.0}), test::column({1.0}));
            const Zonotope S(test::vec({c}), test::column({1.0}));
            apart += aux_compare("touching", Z, S, 0.0);
        }
        test::check(apart > 0, "some sets are apart");
        // apart by little, where one of CORA.cpp's two directions separates and the other does not
        const Zonotope normal(test::vec({0.0, 0.0}), Tensor::from_data({-2.0, 2.0}, {1, 2}));
        aux_compare_own(
            "separated by the normal only", normal,
            Zonotope(test::vec({0x1p-42, 3.0}), Tensor::from_data({2.0, 0.0, -2.0, 3.0}, {2, 2})),
            0.0, 2.0, {1.0, 1.0}, {0.0, 0.0});
        const Zonotope gap(test::vec({0.0, 0.0}), Tensor::from_data({-2.0, 0.0}, {1, 2}));
        aux_compare_own("separated by the widest gap only", gap,
                        Zonotope(test::vec({-0x1.000000008p+0, 1.0}),
                                 Tensor::from_data({0.0, 0.0, -2.0, 0.0}, {2, 2})),
                        0.0, 2.0, {0.0, 0.0}, {0.0, 1.0});
        // apart by less than the tolerance: they meet, checked or not
        const Zonotope point(test::vec({0.0}), test::column({0.01}));
        aux_compare_own("apart by less than the tolerance", point,
                        Zonotope(test::vec({0.5}), test::column({0.01})), 0.5, 0.96, {0.0}, {0.0});
        // the answer does not depend on the check of the linear programs
        const cora::LinProgCheckScope off("off");
        aux_compare_own("within the tolerance, unchecked", point,
                        Zonotope(test::vec({0.5}), test::column({0.01})), 0.5, 0.96, {0.0}, {0.0});
    });
    // a tolerance counts once: [9, 11] and [0, 7.5] are 1.5 apart, more than the tolerance 1
    oracle::run("zonotope.isIntersectingExact", [](oracle::Random &) {
        const cora::lean::DTypeScope binary64("binary64");
        const Zonotope Z(test::vec({10.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
        const Zonotope below(test::vec({3.75, 0.0}), Tensor({{3.75, 0.0}, {0.0, 1.0}}));
        const cora::sets::Interval open(test::vec({-std::numeric_limits<double>::infinity(), -1.0}),
                                        test::vec({7.5, 1.0}));
        test::check(aux_compare("1.5 apart at tol 1", Z, below, 1.0), "isIntersecting: apart");
        test::check(!aux_compare("1.5 apart at tol 2", Z, below, 2.0), "isIntersecting: meet");
        test::check(!Z.is_intersecting(open, "exact", 1.0), "isIntersecting: apart, open");
        const cora::LinProgCheckScope off("off");
        test::check(!Z.is_intersecting(below, "exact", 1.0), "isIntersecting: apart, unchecked");
        // small boxes (1.5, 0.5) apart: only the program with tol in its generators looks along x1
        const Zonotope small(test::vec({0.0, 0.0}), Tensor({{0.01, 0.0}, {0.0, 0.001}}));
        const Zonotope off_x(test::vec({1.5, 0.5}), small.generators());
        test::check(aux_compare("apart along x1", small, off_x, 1.0), "isIntersecting: apart, x1");
    });
    // nothing meets the empty interval
    test::oracle::run("zonotope.isIntersectingExact", [](test::oracle::Random &rnd) {
        test::check(!rnd.zonotope(3, 5).is_intersecting(cora::sets::Interval::empty(3)),
                    "isIntersecting: the empty interval");
    });
    // intervals, some with axes of width 0, and ends that are not dyadic
    test::oracle::run("zonotope.isIntersectingExact", [](test::oracle::Random &rnd) {
        const cora::lean::DTypeScope binary64("binary64");
        int apart = 0;
        for (int64_t n = 1; n <= 4; ++n) {
            for (const double shift : {0.0, 4.0, 40.0}) {
                const Zonotope Z = rnd.zonotope(n, n + 1);
                const Tensor lo = rnd.point(n) * 0.3 + shift;
                const Tensor width = rnd.point(n).abs() * 0.7;
                std::vector<double> flat = width.data();
                flat[0] = n > 1 ? 0.0 : flat[0];
                const Interval I(lo, lo + Tensor::from_data(flat, {n}));
                apart += aux_compare_interval("interval " + std::to_string(n), Z, I, I, 0.0);
            }
        }
        test::check(apart > 0, "some intervals are apart");
    });
    // ends below and above the reach of Z are cut there
    test::oracle::run("zonotope.isIntersectingExact", [](test::oracle::Random &) {
        const cora::lean::DTypeScope binary64("binary64");
        const Zonotope Z(test::vec({0.0, 0.0}), Tensor::from_data({1.0, 0.0, 0.0, 1.0}, {2, 2}));
        const double inf = std::numeric_limits<double>::infinity();
        for (const double low : {-10.0, 0.5, 2.0}) {
            const Interval I(test::vec({low, -inf}), test::vec({inf, 0.0}));
            aux_compare_interval("infinite ends", Z, I,
                                 Interval(test::vec({low, -4.0}), test::vec({4.0, 0.0})), 0.0);
        }
    });
    return test::finish("lean zonotope is_intersecting");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
