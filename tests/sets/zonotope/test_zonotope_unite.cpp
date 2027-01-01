// test_zonotope_unite - zonotope unite: a zonotope that contains the union of zonotopes

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contSet/@zonotope/or.m
// PROPERTY: contSet/@zonotope/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

Zonotope box(double lo, double hi, double lo2, double hi2) {
    return {vec({(lo + hi) / 2, (lo2 + hi2) / 2}),
            Tensor({{(hi - lo) / 2, 0.0}, {0.0, (hi2 - lo2) / 2}})};
}

/// Two intervals [0, 1]^2 and [2, 3] x [0, 1]: every method encloses the interval [0, 3] x [0, 1],
/// and linprog and iterative give just that; two points give the segment between them.
void unions_by_hand(const std::string &b) {
    const Zonotope A = box(0, 1, 0, 1), B = box(2, 3, 0, 1);
    for (const char *method : {"linprog", "tedrake", "iterative", "parallelotope"}) {
        const Zonotope U = A.unite(B, method);
        const Interval hull = U.interval();
        check(close(hull.inf(), std::vector<double>{0, 0}, 1e-9) &&
                  close(hull.sup(), std::vector<double>{3, 1}, 1e-9),
              std::string(b) + ": " + method + ": the hull of two intervals is [0, 3] x [0, 1]");
        check(U.contains(A, "exact", 1e-9) && U.contains(B, "exact", 1e-9),
              std::string(b) + ": " + method + ": it contains both");
    }
    const Zonotope p(vec({0.0, 0.0}), Tensor::zeros({0, 2})),
        q(vec({2.0, 0.0}), Tensor::zeros({0, 2}));
    const Zonotope S = p.unite(q);
    check(close(S.center(), std::vector<double>{1, 0}, 1e-9) &&
              S.generators().shape() == std::vector<int64_t>({1, 2}) &&
              close(S.generators().abs(), std::vector<double>{1, 0}, 1e-9),
          b + ": two points give the segment between them");
    const Zonotope same = A.unite(A);
    check(close(same.interval().sup(), std::vector<double>{1, 1}, 1e-9), b + ": a set with itself");
    // no other set
    check(close(A.unite(std::vector<Zonotope>{}).center(), A.center(), 0), b + ": no other set");
}

/// "tedrake" on two sets with a shared generator, whose pairwise enclosure has a zero column.
void tedrake_with_a_shared_generator(const std::string &b) {
    const Zonotope A = box(-1, 1, -1, 1), B(vec({2.0, 1.0}), Tensor({{1.0, 0.0}, {0.5, 1.0}}));
    const Zonotope U = A.unite(B, "tedrake");
    check(U.contains(A, "exact", 1e-8) && U.contains(B, "exact", 1e-8),
          b + ": tedrake holds both sets");
    const Interval hull = U.interval(), base = A.unite(B, "iterative").interval();
    check((hull.sup() - hull.inf()).sum().item() <= (base.sup() - base.inf()).sum().item() + 1e-8,
          b + ": tedrake is no wider than the pairwise enclosure");
}

/// An interval and a point enter as zonotopes; three sets take the unpaired one into the next
/// level.
void other_operands_and_odd_counts(const std::string &b) {
    const Zonotope A = box(0, 1, 0, 1);
    const Interval I(vec({2.0, 0.0}), vec({3.0, 1.0}));
    check(close(A.unite(I).interval().sup(), std::vector<double>{3, 1}, 1e-9), b + ": an interval");
    check(close(A.unite(test::vec({5.0, 0.5})).interval().sup(), std::vector<double>{5, 1}, 1e-9),
          b + ": a point");
    const Zonotope C = box(-4, -3, 0, 1);
    for (const char *method : {"linprog", "tedrake", "iterative", "parallelotope"}) {
        const Zonotope U = A.unite(std::vector<Zonotope>{box(2, 3, 0, 1), C}, method);
        check(U.contains(A, "exact", 1e-9) && U.contains(C, "exact", 1e-9) &&
                  U.contains(box(2, 3, 0, 1), "exact", 1e-9),
              std::string(b) + ": " + method + ": three sets");
    }
    // the registry's unite (CORA's or) is the same operation
    const Set S = unite(A, box(2, 3, 0, 1));
    check(close(S.get().interval().sup(), std::vector<double>{3, 1}, 1e-9), b + ": the registry");
}

/// Stated property: the result contains every set of the union, for random zonotopes, also when
/// they are flat.
void union_contains_the_sets(const std::string &b) {
    cora::Rng rng(131);
    for (const auto &[n, m] : {std::pair{2, 3}, {3, 4}}) {
        std::vector<Zonotope> Zs;
        Zs.reserve(3);
        for (int k = 0; k < 3; ++k) {
            Zs.push_back(Zonotope::generate_random(rng, n, std::nullopt, m));
        }
        for (const char *method : {"linprog", "tedrake", "iterative", "parallelotope"}) {
            const Zonotope U = Zs[0].unite(std::vector<Zonotope>{Zs[1], Zs[2]}, method);
            for (const Zonotope &Z : Zs) {
                check(U.contains(Z, "exact", 1e-8),
                      std::string(b) + ": " + method + ": it contains a set");
            }
        }
    }
    // flat sets: a segment and a point in the plane
    const Zonotope seg(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
    const Zonotope pt(vec({3.0, 0.0}), Tensor::zeros({0, 2}));
    const Zonotope U = seg.unite(pt);
    check(U.contains(seg, "exact", 1e-8) && U.contains(pt, "exact", 1e-8), b + ": flat sets");
}

/// With an order the union still contains the sets and has at most order * n generators; the
/// parallelotope has order 1 whatever is asked.
void to_an_order(const std::string &b) {
    Rng rng(17);
    for (int round = 0; round < 5; ++round) {
        const Zonotope A = Zonotope::generate_random(rng, 2, std::nullopt, 5),
                       B = Zonotope::generate_random(rng, 2, std::nullopt, 6);
        for (const char *method : {"linprog", "tedrake", "iterative", "parallelotope"}) {
            for (const int order : {1, 2}) {
                const Zonotope U = A.unite(B, method, order);
                check(U.contains(A, "exact", 1e-7) && U.contains(B, "exact", 1e-7),
                      b + ": to an order: " + method);
                check(U.nr_generators() <= 2 * order, b + ": the order: " + method);
            }
        }
    }
}

/// Unsupported and unknown methods, an order of 0, other dimensions, an unbounded interval and a
/// batch are refused; with the checks off the union is the same.
void checks_and_their_switch() {
    const Zonotope A = box(0, 1, 0, 1), B = box(2, 3, 0, 1);
    for (const char *method : {"althoff"}) {
        check(test::raises([&] { A.unite(B, method); }, Error::not_supported),
              std::string("unite: ") + method);
    }
    check(test::raises([&] { A.unite(B, "convex"); }, Error::wrong_value), "unite: unknown method");
    check(test::raises([&] { A.unite(B, "linprog", 0); }, Error::wrong_value), "unite: order 0");
    check(test::raises([&] { A.unite(Zonotope::origin(3)); }, Error::dimension_mismatch),
          "unite: dimension");
    const double inf = std::numeric_limits<double>::infinity();
    const Interval unbounded(vec({0.0, 0.0}), vec({inf, 1.0}));
    check(test::raises([&] { A.unite(unbounded); }, Error::wrong_value),
          "unite: an unbounded interval");
    check(test::raises([&] { Zonotope::stack({A, B}).unite(A); }, Error::not_supported),
          "unite: a batch");
    const Tensor on = A.unite(B, "iterative").generators();
    ChecksScope off(false);
    check(close(A.unite(B, "iterative").generators(), on, 0),
          "unite: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        unions_by_hand(b);
        tedrake_with_a_shared_generator(b);
        other_operands_and_odd_counts(b);
        union_contains_the_sets(b);
        to_an_order(b);
    });
    checks_and_their_switch();
    return test::finish("zonotope unite");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
