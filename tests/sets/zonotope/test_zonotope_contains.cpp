// test_zonotope_contains - zonotope contains: a point, a zonotope or an interval in a zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@zonotope/contains_.m
// PROPERTY: contSet/@zonotope/contains_.m
// PROPERTY: contSet/@zonotope/private/priv_zonotopeContainment_pointContainment.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_pointContainment.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/registry.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"
#include "testing.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The diamond |x| + |y| <= 2.
Zonotope diamond() { return Zonotope(vec({0.0, 0.0}), Tensor({{1.0, 1.0}, {1.0, -1.0}})); }

/// Points: inside, on the boundary, outside, and the tolerance that relaxes the boundary.
void points_in_a_diamond(const std::string &b) {
    const Zonotope Z = diamond();
    check(Z.contains(vec({0.0, 0.0})).all(), b + ": the center");
    check(Z.contains(vec({1.0, 1.0})).all(), b + ": the boundary");
    check(Z.contains(Tensor({{0.5, 0.5}, {2.0, 0.0}, {-1.0, 0.5}})).all(),
          b + ": three points, all in");
    check(!Z.contains(Tensor({{0.5, 0.5}, {1.5, 1.5}})).all(), b + ": one of two points is out");
    check(!Z.contains(vec({1.0 + 1e-10, 1.0})).all(), b + ": just outside, default tol");
    check(Z.contains(vec({1.0 + 1e-10, 1.0}), "exact", 1e-6).all(), b + ": just outside, tol 1e-6");
    check(Z.contains(vec({1.0, 1.0}), "exact:venum").all() &&
              Z.contains(vec({1.0, 1.0}), "approx").all(),
          b + ": the other point methods");
}

/// The special cases of CORA's contains_: a point, a box, and a flat zonotope.
void special_zonotopes(const std::string &b) {
    const Zonotope point(vec({1.0, 2.0}), Tensor({{0.0, 0.0}}));
    check(point.contains(vec({1.0, 2.0})).all() && !point.contains(vec({1.0, 2.5})).all(),
          b + ": a point");
    check(point.contains(Zonotope(vec({1.0, 2.0}), Tensor({{0.0, 0.0}}))),
          b + ": a point holds itself");
    check(!point.contains(diamond()), b + ": a point holds no set");
    const Zonotope box(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    check(box.contains(vec({1.0, -1.0})).all() && !box.contains(vec({1.1, 0.0})).all(),
          b + ": a box");
    check(box.contains(Interval(vec({-0.5, -0.5}), vec({0.5, 1.0}))),
          b + ": a box holds an interval");
    check(!box.contains(Interval(vec({-0.5, -0.5}), vec({0.5, 1.5}))),
          b + ": a box, not a larger interval");
    const Zonotope segment(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
    check(segment.contains(vec({0.5, 0.5})).all(), b + ": a segment holds its points");
    check(!segment.contains(vec({0.5, 0.6})).all(), b + ": and no other");
}

/// Sets: a zonotope in a zonotope by both exact methods and by Sadraddini and Tedrake.
void sets_in_the_diamond(const std::string &b) {
    const Zonotope Z = diamond();
    const Zonotope small = 0.5 * Z, large = 1.2 * Z;
    for (const std::string method :
         {"exact", "exact:venum", "exact:polymax", "approx", "approx:st"}) {
        check(Z.contains(small, method), b + ": a half in the diamond, " + method);
        check(!Z.contains(large, method), b + ": 1.2 times is not in, " + method);
    }
    check(Z.contains(Z), b + ": a zonotope holds itself");
    check(Z.contains(Interval(vec({-0.5, -0.5}), vec({0.5, 0.5}))), b + ": an interval inside");
    check(!Z.contains(Interval(vec({-1.5, -1.5}), vec({1.5, 1.5}))), b + ": an interval too large");
    check(Z.contains(small + vec({0.5, 0.0})) && !Z.contains(small + vec({1.5, 0.0})),
          b + ": shifted");
    check(contains(Z, small) && !contains(Z, large), b + ": through the registry");
    check(contains(Z, Interval(vec({-0.5, -0.5}), vec({0.5, 0.5}))),
          b + ": an interval through the registry");
}

/// Stated property: c + s (Z' - c) is in Z for s < 1 and not for s > 1, for random zonotopes, and
/// every sampled point of Z is in Z.
void scaled_copies(const std::string &b) {
    cora::Rng rng(26);
    for (int trial = 0; trial < 6; ++trial) {
        const Zonotope Z = Zonotope::generate_random(rng, 3, std::nullopt, 5);
        const Tensor &c = Z.center();
        const Zonotope inside(c, Z.generators() * 0.9), outside(c, Z.generators() * 1.1);
        for (const std::string method : {"exact", "approx"}) {
            check(Z.contains(inside, method), b + ": 0.9 Z in Z, " + method);
            check(!Z.contains(outside, method), b + ": 1.1 Z not in Z, " + method);
        }
        check(Z.contains(Z.rand_point(20, rng)).all(), b + ": sampled points are in");
        check(Z.contains(Z.rand_point(20, "extreme", rng)).all(), b + ": extreme points are in");
    }
}

/// Polymax ("exact" below dimension 4) agrees with the vertex search on random zonotopes in two
/// and three dimensions, scaled and shifted, and holds a flat zonotope's own segment.
void polymax_agrees_with_venum(const std::string &b) {
    cora::Rng rng(9);
    for (int trial = 0; trial < 8; ++trial) {
        const int64_t n = 2 + trial % 2;
        const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, 4 + trial);
        const Zonotope S = Zonotope::generate_random(rng, n, std::nullopt, 3);
        // S scaled into the radius of Z, then moved, so both answers occur
        const Zonotope T(Z.center() + S.center() * 0.3, S.generators() * (0.15 * (trial + 1)));
        check(Z.contains(T, "exact:polymax") == Z.contains(T, "exact:venum"),
              b + ": polymax and venum agree, trial " + std::to_string(trial));
        check(Z.contains(T) == Z.contains(T, "exact:polymax"), b + ": exact is polymax");
    }
    const Zonotope segment(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
    const Zonotope half(vec({0.0, 0.0}), Tensor({{0.5, 0.5}}));
    check(segment.contains(half, "exact:polymax"), b + ": a flat zonotope holds half of itself");
    check(!segment.contains(half + vec({0.0, 0.1}), "exact:polymax"), b + ": not off its line");
}

/// A zonogon of 4000 generators (the platoon benchmark's projections have thousands): polymax
/// takes one matrix product where the vertex search would not finish.
void large_zonogon(const std::string &b) {
    cora::Rng rng(4);
    const Zonotope Z = Zonotope::generate_random(rng, 2, std::nullopt, 4000);
    const Tensor &c = Z.center();
    const auto start = std::chrono::steady_clock::now();
    check(Z.contains(Zonotope(c, Z.generators() * 0.99)), b + ": 0.99 Z in Z, 4000 generators");
    check(!Z.contains(Zonotope(c, Z.generators() * 1.01)), b + ": 1.01 Z not in Z");
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    check(seconds < 10.0, b + ": 4000 generators in " + std::to_string(seconds) + " s");
}

/// Runs `body` with the certificates of the point test switched off.
struct NoCertificates {
    NoCertificates() { priv_contains_certificates() = false; }
    ~NoCertificates() { priv_contains_certificates() = true; }
    NoCertificates(const NoCertificates &) = delete;
    NoCertificates &operator=(const NoCertificates &) = delete;
};

/// The flags of Z.contains(p) with the certificates and by the linear program alone.
std::pair<std::vector<double>, std::vector<double>> both_answers(const Zonotope &Z, const Tensor &p,
                                                                 Tol tol) {
    const std::vector<double> fast = Z.contains(p, "exact", tol).tensor().data();
    const NoCertificates off;
    return {fast, Z.contains(p, "exact", tol).tensor().data()};
}

/// Points of Z: inside, scaled boundary points about the center (0.5 to 3 times), near the
/// boundary (1 +- 1e-9, 1 +- 1e-5) and random far points, as rows (N, n).
Tensor mixed_points(const Zonotope &Z, cora::Rng &rng) {
    const int64_t n = Z.dim();
    const std::vector<double> c = Z.center().data();
    std::vector<double> rows = Z.rand_point(40, rng).data();
    for (const double factor : {0.5, 0.9, 0.999999, 1.0 - 1e-9, 1.0 + 1e-9, 1.00001, 1.1, 3.0}) {
        for (int trial = 0; trial < 4; ++trial) {
            const std::vector<double> dir = rng.normal(std::size_t(n), 1.0);
            const std::vector<double> b =
                Z.boundary_point(Tensor::like(Z.center(), dir, {n})).data();
            for (int64_t i = 0; i < n; ++i) {
                rows.push_back(c[i] + factor * (b[i] - c[i]));
            }
        }
    }
    const std::vector<double> far = rng.normal(std::size_t(4 * n), 10.0);
    rows.insert(rows.end(), far.begin(), far.end());
    return Tensor::like(Z.center(), rows, {int64_t(rows.size()) / n, n});
}

/// The certificates answer as the linear program alone, on random zonotopes of the facet path (few
/// facets) and of the projections, with duplicate, parallel and zero generators.
void certificates_agree_with_the_program(const std::string &b) {
    cora::Rng rng(61);
    for (const auto &[n, m] : {std::pair{1, 3},
                               {2, 2},
                               {2, 6},
                               {3, 3},
                               {3, 12},
                               {5, 8},
                               {6, 40},
                               {9, 12},
                               {12, 30},
                               {20, 40}}) {
        Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, m);
        for (int variant = 0; variant < 4; ++variant) {
            Tensor G = Z.generators();
            // 1 a repeated generator, 2 a parallel one, 3 a zero one
            if (variant == 1) {
                G = Tensor::concat({G, G.slice(0, 0, 1)}, 0);
            } else if (variant == 2) {
                G = Tensor::concat({G, G.slice(0, 0, 1) * -2.5}, 0);
            } else if (variant == 3) {
                G = Tensor::concat({G, G.zeros_like({1, n})}, 0);
            }
            const Zonotope V(Z.center(), G);
            const auto [fast, lp] = both_answers(V, mixed_points(V, rng), std::nullopt);
            check(fast == lp, b + ": " + std::to_string(n) + "x" + std::to_string(m) + " variant " +
                                  std::to_string(variant) + ": the same answers as the program");
        }
    }
}

/// Zonotopes with fewer generators than dimensions (enlarged by tol) or one generator, and a
/// larger tol: the same answers as the linear program.
void flat_zonotopes_and_tolerances(const std::string &b) {
    cora::Rng rng(62);
    for (const auto &[n, m] : {std::pair{3, 1}, {3, 2}, {6, 4}, {10, 3}}) {
        const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, m);
        const std::vector<double> c = Z.center().data();
        std::vector<double> rows = Z.rand_point(8, rng).data();
        const std::vector<double> off = rng.normal(std::size_t(n) * 8, 1e-3);
        for (std::size_t i = 0; i < off.size(); ++i) {
            rows.push_back(rows[i] + off[i]); // near the flat set, off it by 1e-3
        }
        const Tensor p = Tensor::like(Z.center(), rows, {int64_t(rows.size()) / n, n});
        for (const double tol : {1e-12, 1e-6, 1e-2}) {
            const auto [fast, lp] = both_answers(Z, p, tol);
            check(fast == lp, b + ": flat " + std::to_string(n) + "x" + std::to_string(m) +
                                  ", tol " + std::to_string(tol));
        }
    }
    // a larger tolerance moves the boundary: 1.001 times is in with tol 1e-2 only
    const Zonotope Z = diamond();
    const Tensor p = Tensor({{1.001, 1.001}, {0.5, 0.5}});
    const std::vector<double> loose = Z.contains(p, "exact", 1e-2).tensor().data();
    const std::vector<double> tight = Z.contains(p, "exact", 1e-9).tensor().data();
    check(loose == std::vector<double>{1.0, 1.0} && tight == std::vector<double>{0.0, 1.0},
          b + ": tol moves the boundary");
}

/// A batch of points (2, 3, n) keeps its shape, and float32 gives the answers of float64 away
/// from the boundary.
void batches_and_float32(const std::string &b) {
    cora::Rng rng(63);
    const Zonotope Z = Zonotope::generate_random(rng, 4, std::nullopt, 9);
    const Tensor p = mixed_points(Z, rng).slice(0, 0, 6).reshape({2, 3, 4});
    const Mask mask = Z.contains(p);
    check(mask.tensor().shape() == Shape({2, 3}), b + ": the mask of a batch of points");
    {
        const NoCertificates off;
        check(mask.tensor().data() == Z.contains(p).tensor().data(),
              b + ": a batch, as the program");
    }
    const Zonotope Z32(Z.center().to(DType::float32), Z.generators().to(DType::float32));
    // points about the center: 0.9 of the way to a sampled point, and 50 times as far
    const Tensor &c = Z.center();
    const Tensor q = Z.rand_point(10, rng) - c;
    const Tensor q32 = (q * 0.9 + c).to(DType::float32);
    const Tensor out32 = (q * 50.0 + c).to(DType::float32);
    check(Z32.contains(q32).all() && !Z32.contains(out32).all(), b + ": float32");
}

/// Wrong operands and methods are refused; with the checks off the result is the same.
void checks_and_their_switch() {
    const Zonotope Z = diamond();
    check(test::raises([&] { Z.contains(vec({1.0, 2.0, 3.0})); }, Error::dimension_mismatch),
          "contains: a point of dimension 3");
    check(test::raises([&] { Z.contains(Zonotope(vec({0.0}), Tensor({{1.0}}))); },
                       Error::dimension_mismatch),
          "contains: a zonotope of dimension 1");
    check(test::raises([&] { Z.contains(vec({0.0, 0.0}), "exact", -1.0); }, Error::wrong_value),
          "contains: tol < 0");
    check(test::raises([&] { Z.contains(vec({0.0, 0.0}), "simplex"); }, Error::no_specific_alg),
          "contains: unknown method");
    check(test::raises([&] { Z.contains(Z, "approx:stDual"); }, Error::not_supported),
          "contains: approx:stDual");
    check(test::raises([&] { Z.contains(Z, "sampling"); }, Error::not_supported),
          "contains: sampling");
    check(test::raises([&] { Zonotope::stack({Z, Z}).contains(Z); }, Error::not_supported),
          "contains: a batch");
    const bool on = Z.contains(0.5 * Z);
    ChecksScope off(false);
    // the same with the checks off
    check(Z.contains(0.5 * Z) == on, "contains: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        points_in_a_diamond(b);
        special_zonotopes(b);
        sets_in_the_diamond(b);
        scaled_copies(b);
        polymax_agrees_with_venum(b);
        large_zonogon(b);
        certificates_agree_with_the_program(b);
        flat_zonotopes_and_tolerances(b);
        batches_and_float32(b);
    });
    checks_and_their_switch();
    return test::finish("zonotope contains");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
