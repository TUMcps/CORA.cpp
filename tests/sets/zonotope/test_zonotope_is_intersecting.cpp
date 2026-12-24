// test_zonotope_is_intersecting - zonotope is_intersecting: whether a zonotope meets another set

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/isIntersecting_.m
// PROPERTY: contSet/@zonotope/isIntersecting_.m
// PROPERTY: coracpp/zonotope/around_interval

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/registry.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/exact_rational.h"
#include "sets/zonotope/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: squares apart, touching, within tol; a diamond and an interval near its corner,
/// which their interval enclosures (type "approx") cannot tell apart.
void intersecting_known(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const auto square_at = [](double x) {
        return Zonotope(vec({x, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    };
    check(Z.is_intersecting(square_at(1.5)), b + ": overlapping squares");
    check(Z.is_intersecting(square_at(2.0)), b + ": touching squares");
    check(!Z.is_intersecting(square_at(3.0)), b + ": squares apart");
    check(!Z.is_intersecting(square_at(2.0 + 1e-6)), b + ": apart by 1e-6 at the default tol");
    check(Z.is_intersecting(square_at(2.0 + 1e-6), "exact", 1e-5), b + ": and within tol 1e-5");

    const Zonotope diamond(vec({0.0, 0.0}), Tensor({{0.5, 0.5}, {0.5, -0.5}}));
    const Interval corner(vec({0.6, 0.6}), vec({1.0, 1.0}));
    check(!diamond.is_intersecting(corner), b + ": the diamond |x| + |y| <= 1 misses [0.6, 1]^2");
    check(diamond.is_intersecting(corner, "approx"),
          b + ": their interval enclosures meet, so 'approx' says true");
    check(diamond.is_intersecting(Interval(vec({0.2, 0.2}), vec({1.0, 1.0}))),
          b + ": an interval that cuts the diamond");
    check(!diamond.is_intersecting(Zonotope(vec({0.9, 0.9}), Tensor({{0.1, 0.1}}))),
          b + ": a segment beyond the corner");

    check(diamond.is_intersecting(vec({0.5, 0.5})).all(), b + ": a point on the boundary");
    // points and registry
    check(!diamond.is_intersecting(vec({0.6, 0.6})).all(), b + ": a point outside");
    check(!diamond.is_intersecting(Tensor({{0.0, 0.0}, {0.6, 0.6}})).all(),
          b + ": points: all must be in");
    check(is_intersecting(Z, square_at(1.5)), b + ": through the registry");
    check(!is_intersecting(Z, Interval(vec({3.0, 0.0}), vec({4.0, 1.0}))),
          b + ": zonotope and interval through the registry");
}

/// Stated property: symmetric; true when a sampled point of one lies in the other; false when a
/// separating direction exists.
void intersecting_property(const std::string &b) {
    cora::Rng rng(26);
    for (int k = 0; k < 30; ++k) {
        const Zonotope Z1 = Zonotope::generate_random(rng, 3, std::nullopt, 4);
        std::vector<double> shift(3);
        rng.uniform(shift.data(), 3, -15.0, 15.0);
        const Zonotope Z2 = Zonotope::generate_random(rng, 3, std::nullopt, 3) + vec(shift);
        const bool res = Z1.is_intersecting(Z2);
        check(res == Z2.is_intersecting(Z1), b + ": symmetric");
        if (Z1.contains(Z2.rand_point(5, rng), "exact", 0.0).all()) {
            check(res, b + ": a point of Z2 is in Z1");
        }
        for (int j = 0; j < 100; ++j) {
            const std::vector<double> d = test::random_direction(rng, 3);
            std::vector<double> minus(d);
            for (double &x : minus) {
                x = -x;
            }
            if (test::support(Z1, d) + test::support(Z2, minus) < 0) {
                check(!res, b + ": separated");
            }
        }
        // approx never misses an intersection
        if (res) {
            check(Z1.is_intersecting(Z2, "approx"), b + ": approx never misses an intersection");
        }
    }
}

/// Without a tolerance sets that are 1e-15 apart do not meet, by either method; tol relaxes.
void no_default_tolerance(const std::string &b) {
    const Zonotope Z(test::vec({0.0}), test::column({1.0}));
    const Zonotope S(test::vec({2.0 + 1e-15}), test::column({1.0}));
    for (const std::string method : {"exact", "approx"}) {
        test::check(!Z.is_intersecting(S, method), b + " " + method + ": apart without tol");
        test::check(Z.is_intersecting(S, method, 1e-12), b + " " + method + ": an explicit tol");
        ToleranceScope loose(1e-12);
        test::check(Z.is_intersecting(S, method), b + " " + method + ": the scope's tol");
    }
}

/// The refusals, and the call with the checks off.
void checks_and_their_switch() {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}})), Z1(vec({0.0}), Tensor({{1.0}}));
    check(test::raises([&] { Z.is_intersecting(Z1); }, Error::dimension_mismatch),
          "is_intersecting: dimensions");
    check(test::raises([&] { Z.is_intersecting(vec({1.0})); }, Error::dimension_mismatch),
          "is_intersecting: points");
    check(test::raises([&] { Z.is_intersecting(Z, "other"); }, Error::wrong_value),
          "is_intersecting: type");
    check(test::raises([&] { Z.is_intersecting(Z, "exact", -1.0); }, Error::wrong_value),
          "is_intersecting: tol");
    check(test::raises([&] { Zonotope::stack({Z, Z}).is_intersecting(Z); }, Error::not_supported),
          "is_intersecting: batch");
    ChecksScope off(false);
    check(Z.is_intersecting(Z), "is_intersecting: the same with the checks off");
}

/// Stated property: the answer for sets times s is that of the sets, for s from 1e-300 to 1e300 (at
/// tol 0, which is absolute): overlapping sets, sets apart in no coordinate alone, and flat ones.
/// With and without the check of the program.
void every_scale(const std::string &b, const std::string &setting) {
    const LinProgCheckScope scope(setting);
    const Zonotope diamond(vec({0.0, 0.0}), Tensor({{0.5, 0.5}, {0.5, -0.5}}));
    const Zonotope corner(vec({0.8, 0.8}), Tensor({{0.2, 0.0}, {0.0, 0.2}}));
    const Zonotope reaching(vec({0.8, 0.8}), Tensor({{0.35, 0.0}, {0.0, 0.35}}));
    const Zonotope segment(vec({0.0, 0.0}), Tensor({{1.0, 1.0}})),
        parallel(vec({0.1, 0.0}), Tensor({{1.0, 1.0}})),
        crossing(vec({0.1, 0.0}), Tensor({{1.0, -1.0}}));
    for (int e = -300; e <= 300; e += 10) {
        const double s = std::pow(10.0, e);
        const std::string at = " at 1e" + std::to_string(e);
        check(!(diamond * s).is_intersecting(corner * s, "exact", 0.0), b + ": apart" + at);
        check((diamond * s).is_intersecting(reaching * s, "exact", 0.0), b + ": overlapping" + at);
        check(!(segment * s).is_intersecting(parallel * s, "exact", 0.0), b + ": parallel" + at);
        check((segment * s).is_intersecting(crossing * s, "exact", 0.0), b + ": crossing" + at);
        // one coordinate of the size s, the other of the size 1
        const Tensor sizes = Tensor({{1.0, s}});
        const auto mixed = [&](const Zonotope &Z) {
            return Zonotope(Z.center().multiply(sizes.squeeze(0)), Z.generators().multiply(sizes));
        };
        check(!mixed(diamond).is_intersecting(mixed(corner), "exact", 0.0),
              b + ": mixed sizes, apart" + at);
        check(mixed(diamond).is_intersecting(mixed(reaching), "exact", 0.0),
              b + ": mixed sizes, overlapping" + at);
    }
}

/// The sets of the bug: the solver's tolerances made sets that are 4 s apart meet below s = 1e-9.
void tiny_sets(const std::string &b, const std::string &setting) {
    const LinProgCheckScope scope(setting);
    for (int e = -12; e <= 0; ++e) {
        const double s = std::pow(10.0, e);
        const Tensor G = Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.1, 0.1}});
        const Zonotope Z(vec({0.0, 0.0}), G * s), far(vec({5 * s, 5 * s}), G * (0.01 * s));
        check(!Z.is_intersecting(far) && !far.is_intersecting(Z),
              b + ": apart at 1e" + std::to_string(e) + " at the default tol");
    }
}

/// Checked, an interval whose center overflows is not proved to be apart from a point in it.
void overflowing_center(const std::string &b) {
    const LinProgCheckScope scope("on");
    const Interval I(vec({1e308, 0.0}), vec({1.5e308, 1.0}));
    const Zonotope Z(vec({1.2e308, 0.5}), Tensor({{0.0, 0.1}}));
    check(Z.is_intersecting(I, "exact", 0.0), b + ": no proof from a center that overflows");
}

/// A NaN or an infinite entry in a center, a generator or a point has no answer, whatever the
/// method; the infinite ends of an interval are meant, and its NaN are not.
void not_finite(const std::string &b) {
    constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
    constexpr double kInf = std::numeric_limits<double>::infinity();
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.5, 0.5}}));
    const Interval box(vec({0.0, 0.0}), vec({0.1, 0.1}));
    const auto refused = [&](const auto &call, const std::string &what) {
        check(test::raises(call, Error::reach_set_explosion), b + ": refused: " + what);
    };
    for (const std::string method : {"exact", "approx"}) {
        for (const double bad : {kNan, kInf, -kInf}) {
            const std::string at = ", " + method + ", " + std::to_string(bad);
            const Zonotope center(vec({bad, 0.0}), Z.generators());
            const Zonotope generator(Z.center(), Tensor({{1.0, 0.0}, {bad, 1.0}}));
            // either set, whatever the other operand is
            for (const Zonotope &S : {center, generator}) {
                refused([&] { return Z.is_intersecting(S, method); }, "the second set" + at);
                refused([&] { return S.is_intersecting(Z, method); }, "the first set" + at);
                refused([&] { return S.is_intersecting(box, method); }, "with an interval" + at);
                refused([&] { return S.is_intersecting(vec({0.0, 0.0}), method).all(); },
                        "with a point" + at);
            }
            refused([&] { return Z.is_intersecting(vec({0.0, bad}), method).all(); },
                    "a point" + at);
        }
        refused([&] { return Z.is_intersecting(Interval(vec({kNan, 0.0}), box.sup()), method); },
                "a NaN in an interval, " + method);
    }
    // half spaces, a strip and the plane
    for (const std::string method : {"exact", "approx"}) {
        const auto meets = [&](double a, double b1, double c, double d) {
            return Z.is_intersecting(Interval(vec({a, b1}), vec({c, d})), method);
        };
        check(meets(1.0, -kInf, kInf, kInf) && meets(-kInf, -kInf, -1.0, kInf) &&
                  meets(-kInf, -kInf, kInf, kInf) && meets(-kInf, 1.4, kInf, 1.6),
              b + ": an unbounded interval meets the zonotope, " + method);
        check(!meets(1.6, -kInf, kInf, kInf) && !meets(-kInf, -kInf, -3.0, kInf) &&
                  !meets(-kInf, 1.6, kInf, 1.7) && !meets(1e6, -kInf, kInf, kInf),
              b + ": an unbounded interval apart from it, " + method);
    }
}


// Intervals ---------------------------------------------------------------------------------------

using Q = ExactRational;

/// Whether the zonotope Z, a generator per axis, encloses the interval I, computed exactly.
bool encloses(const Zonotope &Z, const Interval &I) {
    const std::vector<double> c = Z.center().data(), low = I.inf().data(), high = I.sup().data();
    const HostZonotope box = priv_host_zonotope(Z);
    for (std::size_t i = 0; i < c.size(); ++i) {
        Q r;
        for (std::size_t j = 0; j < std::size_t(box.m); ++j) {
            r = r + Q::from_double(std::abs(box.G[i * std::size_t(box.m) + j]));
        }
        const Q mid = Q::from_double(c[i]);
        if (Q::from_double(low[i]) < mid - r || mid + r < Q::from_double(high[i])) {
            return false;
        }
    }
    return true;
}

/// An interval of dimension n with ends of the sizes 2^-70 to 2^20.
Interval random_interval(cora::Rng &rng, int64_t n) {
    const std::vector<double> size = rng.uniform(std::size_t(2 * n), -70.0, 20.0);
    const std::vector<double> part = rng.uniform(std::size_t(2 * n), -1.0, 1.0);
    std::vector<double> low, high;
    for (std::size_t i = 0; i < std::size_t(n); ++i) {
        const std::size_t k = i + std::size_t(n);
        const double a = std::exp2(size[i]) * part[i], c = std::exp2(size[k]) * part[k];
        low.push_back(std::min(a, c));
        high.push_back(std::max(a, c));
    }
    return Interval(vec(low), vec(high));
}

/// Stated property: the zonotope that the checked programs take for an interval encloses it, in
/// both types; Interval::zonotope(), rounded to nearest, misses an end of some.
void zonotopes_around_intervals(const std::string &b) {
    // 1. ends that the center and the radius lose
    std::vector<Interval> sets{Interval(vec({-1e-20}), vec({1.0})),
                               Interval(vec({-1e-17}), vec({1.0})),
                               Interval(vec({-1.0}), vec({1e-17})),
                               Interval(vec({-1e-20, 0.5, -1.0}), vec({1.0, 0.5, 1e-300}))};
    for (const Interval &I : sets) {
        check(!encloses(I.zonotope(), I), b + ": the case loses an end to nearest");
    }
    // 2. ends of many sizes
    cora::Rng rng(29);
    for (int trial = 0; trial < 300; ++trial) {
        sets.push_back(random_interval(rng, 1 + trial % 4));
    }
    for (const Interval &I : sets) {
        check(encloses(priv_zonotope_around(I), I), b + ": the zonotope encloses the interval");
        const Interval single(I.inf().to(DType::float32), I.sup().to(DType::float32));
        const Zonotope Z = priv_zonotope_around(single);
        check(Z.generators().dtype() == DType::float32 && encloses(Z, single),
              b + ": the zonotope encloses the interval, float32");
    }
    // 3. an axis without a radius has no generator, a point none at all
    const Interval flat(vec({0.1, 2.0}), vec({0.1, 3.0})), point(vec({0.1, 2.0}), vec({0.1, 2.0}));
    check(priv_zonotope_around(flat).nr_generators() == 1 &&
              priv_zonotope_around(point).nr_generators() == 0,
          b + ": axes without a radius");
}

/// priv_separates: a direction of another length, of zeros or with a NaN proves nothing, and only
/// a strict gap does.
void directions() {
    const auto square_at = [](double x) {
        return Zonotope(Tensor::from_data({x, 0.0}, {2}),
                        Tensor::from_data({1.0, 0.0, 0.0, 1.0}, {2, 2}));
    };
    const HostZonotope near = priv_host_zonotope(square_at(0.0));
    const HostZonotope far = priv_host_zonotope(square_at(3.0));
    check(priv_separates(near, far, 0.0, {1.0, 0.0}), "a direction towards the other square");
    check(!priv_separates(near, far, 0.0, {-1.0, 0.0}), "away from it");
    check(!priv_separates(near, far, 0.0, {1.0}), "a direction of another length");
    check(!priv_separates(near, far, 0.0, {0.0, 0.0}), "the zero direction");
    check(!priv_separates(near, far, 0.0, {std::nan(""), 0.0}), "a NaN in the direction");
    check(!priv_separates(near, far, 1.0, {1.0, 0.0}), "within the tolerance");
    check(!priv_separates(near, priv_host_zonotope(square_at(2.0)), 0.0, {1.0, 0.0}),
          "squares that touch");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        for (const std::string setting : {"on", "off"}) {
            every_scale(b, setting);
            tiny_sets(b, setting);
        }
        not_finite(b);
        overflowing_center(b);
        zonotopes_around_intervals(b);
        intersecting_known(b);
        intersecting_property(b);
        no_default_tolerance(b);
    });
    checks_and_their_switch();
    directions();
    return test::finish("zonotope is_intersecting");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
