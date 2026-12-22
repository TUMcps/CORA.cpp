// test_specification_check_finite - a set or a point with NaN has no answer to a specification
//
// Every type of specification on every set class, timed and untimed, against zonotopes with NaN in
// the center or a generator and with infinite entries: Error::reach_set_explosion, never
// "satisfied" and never "violated". Bounds that are meant to be infinite keep their answer.

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's checks answer on a set with NaN

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "sets/cont_set/private/priv_check_finite.h"
#include "testing.h"

#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

/// The zonotope with the center c and the generators (g, 0) and (0, 1).
Zonotope zono(double c1, double c2, double g) {
    return Zonotope(Tensor({c1, c2}), Tensor({{g, 0.0}, {0.0, 1.0}}));
}

/// The zonotopes that have no answer, each with its name.
std::vector<std::pair<std::string, Zonotope>> broken() {
    return {{"a NaN in the center", zono(kNaN, 50, 1)},
            {"a center of NaN", zono(kNaN, kNaN, 1)},
            {"a NaN in a generator", zono(50, 50, kNaN)},
            {"an infinite center", zono(kInf, 50, 1)},
            {"a center of -inf", zono(-kInf, 50, 1)},
            {"an infinite generator", zono(50, 50, kInf)}};
}

/// The box [-1, 1]^2 as the halfspaces of a polytope.
Polytope box() {
    return Polytope(Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}}),
                    Tensor({1.0, 1.0, 1.0, 1.0}));
}

/// The halfspace x1 <= b.
Polytope below(double b) { return Polytope(Tensor({{1.0, 0.0}}), Tensor({b})); }

/// The sets of the specifications, each with its name.
std::vector<std::pair<std::string, Set>> targets() {
    using tensor::Expr;
    const Tensor eye({{1.0, 0.0}, {0.0, 1.0}}), zero({0.0, 0.0});
    const Expr disk = Expr::var(0) * Expr::var(0) + Expr::var(1) * Expr::var(1) - 1.0;
    return {{"interval", Interval(Tensor({-1.0, -1.0}), Tensor({1.0, 1.0}))},
            {"halfspace", below(1.0)},
            {"polytope", box()},
            {"unbounded polytope", Polytope(eye, Tensor({1.0, 1.0}))},
            {"zonotope", Zonotope(zero, eye)},
            {"con_zonotope", ConZonotope(zero, eye, Tensor({{1.0, 1.0}}), Tensor({0.5}))},
            {"ellipsoid", Ellipsoid(zero, eye)},
            {"level set", LevelSet(disk, 2, CompOp::le)},
            {"fullspace", Fullspace(2)}};
}

/// Whether the check has an operation for the pair of classes: a finite set gets an answer.
bool has_operation(const Specification &spec) {
    return !test::raises([&] { (void)spec.check(zono(50, 50, 1)); }, Error::noops);
}

/// Every type and every class of set: no answer on a set with NaN or infinite entries.
void table(const std::string &b) {
    int pairs = 0;
    for (const auto &[target, S] : targets()) {
        for (const Specification &spec : {Specification::safe_set(S), Specification::unsafe_set(S),
                                          Specification::invariant(S)}) {
            if (!has_operation(spec)) {
                continue;
            }
            ++pairs;
            const Specification timed = spec.with_time(0, 1);
            for (const auto &[entry, Z] : broken()) {
                const std::string name = b + ": " + target + ", " + entry;
                check(test::raises([&] { (void)spec.check(Z); }, Error::reach_set_explosion), name);
                check(test::raises([&] { (void)timed.check(Z, {0.5, 1}); },
                                   Error::reach_set_explosion),
                      name + ", timed");
                check(timed.check(Z, {2, 3}), name + ": holds outside the window");
            }
        }
    }
    check(pairs >= 24, b + ": the pairs with an operation, " + std::to_string(pairs));
}

/// A constrained zonotope whose entries overflowed: the constructor refuses such entries, but an
/// operation gives them.
ConZonotope overflowed() {
    const Tensor huge({{1e200, 0.0}, {0.0, 1e200}});
    return ConZonotope(Tensor({1.0, 0.0}), huge, Tensor({{1.0, 1.0}}), Tensor({0.5}))
        .linear_map(huge);
}

/// The other classes of reachable sets against a polytope.
void classes(const std::string &b) {
    const Zonotope bad = zono(kNaN, 0, 1), good = zono(0, 0, 1);
    const std::vector<std::pair<std::string, Set>> sets = {{"poly_zonotope", PolyZonotope(bad)},
                                                           {"zono_bundle", ZonoBundle({good, bad})},
                                                           {"con_zonotope", overflowed()}};
    for (const auto &[name, S] : sets) {
        check(test::raises([&] { (void)Specification::unsafe_set(box()).check(S); },
                           Error::reach_set_explosion),
              b + ": " + name);
    }
}

/// A reachable set with a NaN over some steps only, as the windows of a decayed state: x1 = 0 lies
/// in the unsafe set x1 <= 5 and outside the safe set x1 >= 5, and the last set is finite again.
void windows_of_a_reach_set(const std::string &b) {
    ReachSet<> R;
    R.time_step = 0.5;
    R.time_interval = {zono(0, 0, 1), zono(0, 0, kNaN), zono(0, 0, 0)};
    R.time_point = {zono(0, 0, 1), zono(0, 0, 1), zono(0, 0, 0), zono(0, 0, 0)};
    const Specification unsafe = Specification::unsafe_set(below(5)).with_time(0.7, 0.8);
    const Specification safe =
        Specification::safe_set(Polytope(Tensor({{-1.0, 0.0}}), Tensor({-5.0})))
            .with_time(0.7, 0.8);
    check(test::raises([&] { (void)unsafe.check(R); }, Error::reach_set_explosion),
          b + ": an unsafe set over the steps with NaN");
    check(test::raises([&] { (void)safe.check(R); }, Error::reach_set_explosion),
          b + ": a safe set over the steps with NaN");
    check(test::raises([&] { (void)Specification::safe_set(below(5)).check(R); },
                       Error::reach_set_explosion),
          b + ": the whole reach set, the last step finite");
    // the finite steps keep their answer
    check(Specification::safe_set(below(5)).with_time(1.2, 1.3).check(R), b + ": a finite step");
}

/// Points: NaN and infinity have no answer, but only where the point is checked.
void points(const std::string &b) {
    const Tensor x({{0.0, 0.0}, {kNaN, 0.5}, {kInf, 0.5}});
    for (const Specification &spec :
         {Specification::safe_set(below(1)), Specification::unsafe_set(below(-1))}) {
        for (const int64_t i : {1, 2}) {
            check(test::raises([&] { (void)spec.check_points(x.slice(0, i, i + 1)); },
                               Error::reach_set_explosion),
                  b + ": the point " + std::to_string(i));
        }
        check(spec.with_time(0, 1).check_points(x, {0.5, 2, 3}), b + ": outside the window");
    }
}

/// Infinite bounds are meant: the answers stay.
void unbounded_sets(const std::string &b) {
    const Interval half(Tensor({-kInf, 0.0}), Tensor({0.0, 1.0}));
    check(Specification::safe_set(below(1)).check(half), b + ": an unbounded interval, safe");
    check(!Specification::unsafe_set(below(1)).check(half), b + ": an unbounded interval, unsafe");
    check(Specification::safe_set(below(1)).check(below(0)), b + ": an unbounded polytope, safe");
    check(!Specification::safe_set(below(1)).check(below(2)), b + ": an unbounded polytope, left");
    // entries so large that their sum overflows are finite
    const Zonotope large = Zonotope(Tensor({1.5e308, 1.5e308}), Tensor({{1.0, 0.0}}));
    check(!Specification::safe_set(below(1)).check(large), b + ": large finite entries");
}

/// Whether the check refuses the set that make() returns; a constructor may refuse it before.
template <class Make>
bool refused(const Make &make) {
    try {
        priv_check_finite(make());
    } catch (const Error &) {
        return true;
    }
    return false;
}

/// The classes a specification rarely sees: a finite set passes, one with NaN is refused.
void other_classes(const std::string &b) {
    const auto ball = [](double x) { return Capsule(Tensor({x, 0.0}), Tensor({1.0, 0.0}), 1.0); };
    const auto oval = [](double x) {
        return Ellipsoid(Tensor({x, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    };
    const auto poly = [](double x) { return ConPolyZono(zono(x, 0, 1)); };
    const auto shape = [](double x) {
        return Polygon(std::vector<Polytope>{Polytope(Tensor({{x, 0.0}, {1.0, 0.0}, {0.0, 1.0}}))});
    };
    check(!refused([&] { return ball(0); }) && refused([&] { return ball(kNaN); }),
          b + ": capsule");
    check(!refused([&] { return oval(0); }) && refused([&] { return oval(kNaN); }),
          b + ": ellipsoid");
    check(!refused([&] { return poly(0); }) && refused([&] { return poly(kNaN); }),
          b + ": con_poly_zono");
    check(!refused([&] { return shape(0); }) && refused([&] { return shape(kNaN); }),
          b + ": polygon");
}

/// All tests on the active backend.
void all(const std::string &b) {
    table(b);
    classes(b);
    other_classes(b);
    windows_of_a_reach_set(b);
    points(b);
    unbounded_sets(b);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { all(b); });
    {
        const BackendScope lean("lean");
        all("lean");
    }
    return test::finish("test_specification_check_finite");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
