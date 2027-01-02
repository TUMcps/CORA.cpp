// test_zonotope_contains - zonotope contains: a point, a zonotope or an interval in a zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@zonotope/contains_.m
// PROPERTY: contSet/@zonotope/contains_.m
// PROPERTY: coracpp/zonotope/contains_rounded
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_SadraddiniTedrake.m
// PROPERTY: contSet/@zonotope/private/priv_zonotopeContainment_SadraddiniTedrake.m
// PROPERTY: contSet/@zonotope/private/priv_zonotopeContainment_pointContainment.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_pointContainment.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"
#include "testing.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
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
        // a point of the boundary, computed with rounding
        check(Z.contains(Z.rand_point(20, "extreme", rng), "exact", default_tol(DType::float64))
                  .all(),
              b + ": extreme points are in");
    }
}

/// Stated property: with normals of both signs (n >= 3: rationals) the facets hold a scaled copy
/// of Z and refuse one that leaves it by a thousandth.
void facets_in_space(const std::string &b) {
    cora::Rng rng(31);
    for (int trial = 0; trial < 12; ++trial) {
        const int64_t n = 3 + trial % 2;
        const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, n + 2);
        const Tensor d = vec(test::random_direction(rng, static_cast<int>(n)));
        const Tensor x = Z.boundary_point(d) - Z.center();
        for (const double s : {0.999, 1.001}) {
            const Tensor p = Z.center() + x * s;
            check(Z.contains(p, "exact:polymax").all() == (s < 1),
                  b + ": a point by the facets, trial " + std::to_string(trial));
            const Zonotope S(Z.center(), Z.generators() * s);
            check(Z.contains(S, "exact:polymax") == (s < 1),
                  b + ": a set by the facets, trial " + std::to_string(trial));
        }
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

/// At a distance the certificates of the widened set settle points as the program does, also with
/// the rows of a constrained zonotope: near, on either side of the distance, and far points.
void certificates_agree_at_a_distance(const std::string &b) {
    cora::Rng rng(62);
    for (const auto &[n, m] : {std::pair{2, 6}, {3, 12}, {6, 20}, {9, 12}}) {
        const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, m);
        // one row that couples the factors
        const Tensor A = Tensor::like(Z.center(), rng.normal(std::size_t(m), 1.0), {1, m});
        const ConZonotope C(Z.center(), Z.generators(), A, Tensor::like(Z.center(), {0.25}, {1}));
        const Tensor p = mixed_points(Z, rng);
        for (const double tol : {1e-9, 1e-3, 0.1}) {
            const auto [fast, slow] = both_answers(Z, p, tol);
            check(fast == slow, b + ": certificates and program at a distance");
            const std::vector<double> quick = C.contains(p, "exact", tol).tensor().data();
            const NoCertificates off;
            check(quick == C.contains(p, "exact", tol).tensor().data(),
                  b + ": the same with constraints");
        }
    }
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
    check(test::raises([&] { Z.contains(vec({0.0, 0.0}), "sampling"); }, Error::no_specific_alg),
          "contains: sampling takes sets");
    check(test::raises([&] { Zonotope::stack({Z, Z}).contains(Z); }, Error::not_supported),
          "contains: a batch");
    const bool on = Z.contains(0.5 * Z);
    ChecksScope off(false);
    // the same with the checks off
    check(Z.contains(0.5 * Z) == on, "contains: the same with the checks off");
}


// Witnesses ---------------------------------------------------------------------------------------

/// The check of a witness on the square [-1, 1]^2 in [-2, 2]^2: right, slightly wrong, wrong, NaN
/// and infinite; sets with NaN; and a set that no witness proves.
void witnesses(const std::string &b) {
    constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
    constexpr double kInf = std::numeric_limits<double>::infinity();
    const HostZonotope outer{2, 2, {0.0, 0.0}, {2.0, 0.0, 0.0, 2.0}};
    const HostZonotope inner{2, 2, {0.0, 0.0}, {1.0, 0.0, 0.0, 1.0}};
    const HostZonotope larger{2, 2, {0.0, 0.0}, {3.0, 0.0, 0.0, 3.0}};
    const std::vector<double> H{0.5, 0.0, 0.0, 0.5}, Gamma{0.5, 0.0, 0.0, 0.0, 0.5, 0.0};
    check(priv_contains_zonotope(outer, inner, H) && priv_contains_witness(outer, inner, Gamma),
          b + ": a right witness");
    check(!priv_contains_zonotope(outer, larger, H) && !priv_contains_witness(outer, larger, Gamma),
          b + ": no witness for a larger set");
    // a witness of another size, or none
    check(!priv_contains_witness(outer, inner, {}) && !priv_contains_witness(outer, inner, H),
          b + ": a witness of another size");
    for (std::size_t i = 0; i < H.size(); ++i) {
        for (const double bad : {kNan, kInf, -kInf, 1e308}) {
            std::vector<double> wrong = H;
            wrong[i] = bad;
            check(!priv_contains_zonotope(outer, inner, wrong), b + ": NaN or infinite in H");
        }
        std::vector<double> near = H;
        near[i] += 1e-12;
        check(priv_contains_zonotope(outer, inner, near), b + ": a slightly wrong H still proves");
        HostZonotope broken = inner;
        broken.G[i] = kNan;
        check(!priv_contains_zonotope(outer, broken, H) &&
                  !priv_contains_witness(outer, broken, Gamma) &&
                  !priv_contains_witness(broken, inner, Gamma),
              b + ": NaN in a set");
    }
}

/// With more generators than dimensions the rows of the lifting carry the witness: a wrong one is
/// refused, whichever entry is wrong, and never proves a false claim.
void wrong_witnesses(const std::string &b) {
    constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
    // the same generators scaled: Gamma is the scale times the identity
    const HostZonotope outer{2, 3, {1.0, 2.0}, {1.0, 0.5, -0.25, 0.0, 1.0, 0.75}};
    for (const double scale : {0.9, 1.1}) {
        HostZonotope inner = outer;
        for (double &g : inner.G) {
            g *= scale;
        }
        std::vector<double> Gamma(12, 0.0);
        Gamma[0] = Gamma[5] = Gamma[10] = scale;
        check(priv_contains_witness(outer, inner, Gamma) == (scale < 1),
              b + ": the scale as witness");
        for (std::size_t i = 0; i < Gamma.size(); ++i) {
            for (const double bad : {kNan, 1e300, 5.0}) {
                std::vector<double> wrong = Gamma;
                wrong[i] = bad;
                const bool res = priv_contains_witness(outer, inner, wrong);
                check(!res || (scale < 1 && bad == bad), b + ": a wrong witness proves nothing");
            }
        }
    }
}

/// "approx" on every backend, checked or not: at the default tol (relative to the size of the sets)
/// a set that touches the boundary is in Z, also in a flat one, and one that is a relative 1e-10
/// outside is not; a given tol is a distance and holds it.
void touching_sets(const std::string &b, const std::string &setting) {
    const LinProgCheckScope scope(setting);
    cora::Rng rng(7);
    // "approx" compares rounded numbers of the solver: a set that touches needs a tolerance
    const double tol = default_tol(DType::float64);
    for (int trial = 0; trial < 12; ++trial) {
        const int64_t n = 2 + trial % 3;
        const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, 2 * n);
        const std::string at = ", check " + setting + ", trial " + std::to_string(trial);
        check(Z.contains(Z, "approx", tol), b + ": Z in Z" + at);
        check(Z.reduce(1).contains(Z, "approx", tol), b + ": Z in its reduction" + at);
        check((Z * 1e-10).contains(Z * 1e-10, "approx:st", tol), b + ": tiny Z in Z" + at);
        const Zonotope flat = Z.cart_prod(Zonotope(vec({1.0}), Tensor({{0.0}})));
        check(flat.contains(flat, "approx", tol), b + ": a flat Z in Z" + at);
        check(Z.contains(Zonotope(Z.center(), Z.generators() * (1 - 1e-10)), "approx", tol),
              b + ": 1e-10 inside" + at);
        const Zonotope wider(Z.center(), Z.generators() * (1 + 1e-10));
        check(!Z.contains(wider, "approx", tol), b + ": 1e-10 outside" + at);
        check(Z.contains(wider, "approx", 1e-6), b + ": outside within tol" + at);
        // an interval in the zonotope of its axes, whose radius is rounded
        const Interval I = Z.interval();
        check(I.zonotope().contains(I, "approx", tol), b + ": an interval in its zonotope" + at);
    }
}


// Scales ------------------------------------------------------------------------------------------

/// Stated property: a set times s is in Z times s exactly if it is in Z, for s from 1e-300 to
/// 1e300 (at tol 0, which is absolute): 0.9 Z and a point inside, 1.1 Z, 0.01 Z moved out and a
/// point outside. With and without the check of the programs.
void every_scale(const std::string &b, const std::string &setting) {
    const LinProgCheckScope scope(setting);
    cora::Rng rng(19);
    for (const int64_t n : {2, 3, 4}) {
        const Zonotope Z(vec(std::vector<double>(std::size_t(n), 0.0)),
                         Zonotope::generate_random(rng, n, std::nullopt, n + 2).generators());
        const Tensor beyond = Z.interval().sup() * 1.5;
        for (int e = -300; e <= 300; e += 20) {
            const double s = std::pow(10.0, e);
            const Zonotope scaled = Z * s;
            const std::string at = " at 1e" + std::to_string(e) + ", n = " + std::to_string(n);
            for (const std::string method : {"exact", "exact:venum", "exact:polymax", "approx"}) {
                check(scaled.contains(Z * (0.9 * s), method, 0.0), b + ": 0.9 Z, " + method + at);
                check(!scaled.contains(Z * (1.1 * s), method, 0.0), b + ": 1.1 Z, " + method + at);
                check(!scaled.contains(Zonotope(beyond * s, Z.generators() * (0.01 * s)), method,
                                       0.0),
                      b + ": a small set outside, " + method + at);
            }
            check(scaled.contains(Z.generators().slice(0, 0, 1) * (0.5 * s), "exact", 0.0).all(),
                  b + ": a point inside" + at);
            check(!scaled.contains(beyond * s, "exact", 0.0).any(), b + ": a point outside" + at);
        }
    }
}

/// The sets of the bug: generators s I and s / 10, the other set at 5 s. The solver's tolerances
/// hid the difference below s = 1e-9. Also coordinates of the sizes 1 and s, down to the
/// tolerance, and a set far from the origin for its size, at the default tolerance.
void tiny_and_mixed_sets(const std::string &b, const std::string &setting) {
    const LinProgCheckScope scope(setting);
    for (int e = -12; e <= 0; ++e) {
        const double s = std::pow(10.0, e);
        const Tensor G = Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.1, 0.1}});
        const Zonotope Z(vec({0.0, 0.0}), G * s), far(vec({5 * s, 5 * s}), G * (0.01 * s));
        check(!Z.contains(far, "approx:st"), b + ": disjoint sets at 1e" + std::to_string(e));
        // rows of the sizes 1 and s
        const Tensor sizes = Tensor({{1.0, s}});
        const Zonotope M(vec({0.0, 0.0}), G.multiply(sizes));
        check(!M.contains(Zonotope(vec({0.0, 5 * s}), (G * 0.01).multiply(sizes)), "approx") &&
                  M.contains(Zonotope(vec({0.0, 0.5 * s}), (G * 0.4).multiply(sizes)), "approx"),
              b + ": mixed sizes at 1e" + std::to_string(e));
        // the center 1 is far for the size s
        const Zonotope O(vec({1.0, 1.0}), G * s);
        check(O.contains(Zonotope(vec({1.0, 1.0}), G * (0.9 * s)), "approx") &&
                  !O.contains(Zonotope(vec({1.0 + 5 * s, 1.0}), G * (0.01 * s)), "approx"),
              b + ": off the origin at 1e" + std::to_string(e));
    }
}


// Not finite --------------------------------------------------------------------------------------

/// A NaN or an infinite entry in a center, a generator or a point has no answer, whatever the
/// method; the infinite end of an interval has one.
void not_finite(const std::string &b) {
    constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
    constexpr double kInf = std::numeric_limits<double>::infinity();
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.5, 0.5}}));
    const auto refused = [&](const auto &call, const std::string &what) {
        check(test::raises(call, Error::reach_set_explosion), b + ": refused: " + what);
    };
    for (const double bad : {kNan, kInf, -kInf}) {
        const std::string value = std::to_string(bad);
        const Zonotope center(vec({0.0, bad}), Z.generators());
        const Zonotope generator(Z.center(), Tensor({{1.0, 0.0}, {0.0, bad}, {0.5, 0.5}}));
        for (const std::string method : {"exact", "exact:venum", "exact:polymax", "approx"}) {
            // either set, whatever the other operand is
            for (const Zonotope &S : {center, generator}) {
                refused([&] { return Z.contains(S, method); }, "the inner set, " + value);
                refused([&] { return S.contains(Z, method); }, "the outer set, " + value);
                refused([&] { return S.contains(vec({0.0, 0.0}), method).all(); },
                        "points in the set, " + value);
                refused([&] { return S.contains(Interval(vec({0.0, 0.0}), vec({0.1, 0.1}))); },
                        "an interval in the set, " + value);
            }
            refused([&] { return Z.contains(Tensor({{0.0, 0.0}, {bad, 0.0}}), method).all(); },
                    "a point, " + value);
        }
    }
    // an interval: a NaN has no answer; an infinite end is meant, and no zonotope reaches it
    refused([&] { return Z.contains(Interval(vec({kNan, 0.0}), vec({kNan, 0.1}))); }, "interval");
    for (const std::string method : {"exact", "exact:venum", "exact:polymax", "approx"}) {
        check(!Z.contains(Interval(vec({0.0, 0.0}), vec({0.1, kInf})), method) &&
                  !Z.contains(Interval(vec({-kInf, 0.0}), vec({kInf, 0.1})), method),
              b + ": no interval with an infinite end is in it, " + method);
    }
}

/// The sets of other classes: by the facets of the zonotope.
void other_classes(const std::string &b) {
    const Zonotope Z(test::vec({0.0, 0.0}), Tensor({{2.0, 0.0}, {0.0, 2.0}}));
    const Polytope inner(Tensor({{1.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}}),
                         test::vec({1.0, 0.0, 0.0}));
    const Polytope outer(Tensor({{1.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}}),
                         test::vec({3.0, 0.0, 0.0}));
    check(Z.contains(inner) && !Z.contains(outer), b + ": a triangle");
    check(Z.contains(ConZonotope(Zonotope(test::vec({1.0, 1.0}), Tensor({{1.0, 0.0}})))),
          b + ": a constrained zonotope");
    check(Z.contains(Capsule(test::vec({0.0, 0.0}), test::vec({0.5, 0.0}), 0.5)) &&
              !Z.contains(Capsule(test::vec({1.0, 0.0}), test::vec({0.5, 0.0}), 1.0)),
          b + ": a capsule");
    check(Z.contains(EmptySet(2)) && !Z.contains(Fullspace(2)), b + ": empty and everything");
}

} // namespace


/// A tolerance counts once: the segment (1, 1) holds no point farther than tol beyond its end.
void contains_flat_within(const std::string &b) {
    const Zonotope segment(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
    check(segment.contains(vec({1.08, 1.08}), "exact", 0.1).all(), b + ": within tol of the end");
    check(!segment.contains(vec({1.18, 1.18}), "exact", 0.1).all(), b + ": farther than tol");
}


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        points_in_a_diamond(b);
        special_zonotopes(b);
        sets_in_the_diamond(b);
        other_classes(b);
        scaled_copies(b);
        facets_in_space(b);
        polymax_agrees_with_venum(b);
        large_zonogon(b);
        certificates_agree_with_the_program(b);
        certificates_agree_at_a_distance(b);
        flat_zonotopes_and_tolerances(b);
        contains_flat_within(b);
        batches_and_float32(b);
        witnesses(b);
        wrong_witnesses(b);
        not_finite(b);
        touching_sets(b, "auto");
        // with and without the check of the programs
        for (const std::string setting : {"on", "off"}) {
            touching_sets(b, setting);
            every_scale(b, setting);
            tiny_and_mixed_sets(b, setting);
        }
    });
    checks_and_their_switch();
    return test::finish("zonotope contains");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
