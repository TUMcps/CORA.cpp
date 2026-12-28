// test_dynamics_isequal_property - eq, ne and isequal see every entry of random objects

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Niklas Kochdumper
// CORA: contDynamics/@linearSys/isequal.m
// PROPERTY: contDynamics/@linearSys/isequal.m
// PROPERTY: contDynamics/@linearSys/eq.m
// PROPERTY: contDynamics/@linearSys/ne.m
// PROPERTY: contDynamics/@nonlinearSys/isequal.m
// PROPERTY: contDynamics/@nonlinearSys/eq.m
// PROPERTY: contDynamics/@nonlinearSys/ne.m
// PROPERTY: hybridDynamics/@hybridAutomaton/isequal.m
// PROPERTY: hybridDynamics/@hybridAutomaton/eq.m
// PROPERTY: hybridDynamics/@hybridAutomaton/ne.m
// PROPERTY: hybridDynamics/@linearReset/isequal.m
// PROPERTY: hybridDynamics/@linearReset/eq.m
// PROPERTY: hybridDynamics/@linearReset/ne.m
// PROPERTY: hybridDynamics/@location/isequal.m
// PROPERTY: hybridDynamics/@location/eq.m
// PROPERTY: hybridDynamics/@location/ne.m
// PROPERTY: hybridDynamics/@nonlinearReset/isequal.m
// PROPERTY: hybridDynamics/@nonlinearReset/eq.m
// PROPERTY: hybridDynamics/@nonlinearReset/ne.m
// PROPERTY: hybridDynamics/@parallelHybridAutomaton/isequal.m
// PROPERTY: hybridDynamics/@parallelHybridAutomaton/eq.m
// PROPERTY: hybridDynamics/@parallelHybridAutomaton/ne.m
// PROPERTY: hybridDynamics/@transition/isequal.m
// PROPERTY: hybridDynamics/@transition/eq.m
// PROPERTY: hybridDynamics/@transition/ne.m
// PROPERTY: contSet/@levelSet/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using cora::tensor::Expr;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;
using Numbers = std::vector<double>;

/// The next entries of the numbers as a tensor of the shape.
Tensor take(const Numbers &p, std::size_t &at, const std::vector<int64_t> &shape) {
    std::size_t n = 1;
    for (const int64_t s : shape) {
        n *= std::size_t(s);
    }
    const Numbers v(p.begin() + std::ptrdiff_t(at), p.begin() + std::ptrdiff_t(at + n));
    at += n;
    return Tensor::from_data(v, shape);
}

/// Equality against the numbers an object is built of: the same numbers give an equal object, a
/// change of any one of them beyond the tolerance an unequal one, a change far below it an equal
/// one.
template <class Make>
void every_entry_counts(Rng &rng, std::size_t n, const Make &make, const std::string &what) {
    const Numbers p = rng.uniform(n, 1.0, 9.0);
    const auto a = make(p);
    const auto copy = make(p);
    check(a.isequal(copy) && a == copy && !(a != copy), what + ": two equal objects");
    for (std::size_t i = 0; i < n; ++i) {
        Numbers q = p;
        q[i] += 0.5;
        const auto other = make(q);
        check(!a.isequal(other, 1e-9) && !other.isequal(a, 1e-9) && a != other && !(a == other),
              what + ": entry " + std::to_string(i) + " changed");
        q[i] = p[i] * (1.0 + 1e-13);
        check(a.isequal(make(q), 1e-9), what + ": entry " + std::to_string(i) + " within tol");
    }
}

/// A box {x | a_i x_i <= b_i, -a_j x_j <= b_j} of 8 numbers: each of them moves a face, so that no
/// change of one leaves the set the same (the guards and invariants compare as sets).
Polytope box(const Numbers &p, std::size_t &at) {
    const Tensor a = take(p, at, {4}), b = take(p, at, {4});
    const Numbers v = a.data();
    const Tensor A({{v[0], 0.0}, {0.0, v[1]}, {-v[2], 0.0}, {0.0, -v[3]}});
    return {A, b};
}

/// The reset x+ = R x + r at a box guard: 8 + 4 + 2 numbers.
Transition transition(const Numbers &p, std::size_t &at, int64_t target) {
    const Polytope guard = box(p, at);
    const Tensor R = take(p, at, {2, 2}), r = take(p, at, {2});
    return {guard, LinearReset(R, std::nullopt, r), target};
}

/// A location x' = F x + c with a box invariant and one transition: 8 + 14 + 6 numbers.
Location location(const Numbers &p, std::size_t &at) {
    const Polytope invariant = box(p, at);
    const Transition jump = transition(p, at, 0);
    const Tensor F = take(p, at, {2, 2}), c = take(p, at, {2});
    return {"l", invariant, {jump}, LinearSys(F), c};
}

/// Numbers of one location.
constexpr std::size_t kLocation = 28;

/// Linear systems, resets and the parts of a hybrid automaton.
void matrices(Rng &rng, const std::string &b) {
    every_entry_counts(
        rng, 12,
        [](const Numbers &p) {
            std::size_t at = 0;
            const Tensor A = take(p, at, {2, 2}), B = take(p, at, {2, 2}), C = take(p, at, {2, 2});
            return LinearSys(A, B, C);
        },
        b + ": linearSys");
    // the reset x+ = A x + B u + c
    every_entry_counts(
        rng, 10,
        [](const Numbers &p) {
            std::size_t at = 0;
            const Tensor A = take(p, at, {2, 2}), B = take(p, at, {2, 2}), c = take(p, at, {2});
            return LinearReset(A, B, c);
        },
        b + ": linearReset");
    // a transition, a location of it, and automata of locations
    every_entry_counts(
        rng, 14,
        [](const Numbers &p) {
            std::size_t at = 0;
            return transition(p, at, 0);
        },
        b + ": transition");
    every_entry_counts(
        rng, kLocation,
        [](const Numbers &p) {
            std::size_t at = 0;
            return location(p, at);
        },
        b + ": location");
    // an automaton of two locations, two of them in parallel
    const auto automaton = [](const Numbers &p, std::size_t &at) {
        const Location first = location(p, at), second = location(p, at);
        return HybridAutomaton("ha", {first, second});
    };
    every_entry_counts(
        rng, 2 * kLocation,
        [&](const Numbers &p) {
            std::size_t at = 0;
            return automaton(p, at);
        },
        b + ": hybridAutomaton");
    every_entry_counts(
        rng, 4 * kLocation,
        [&](const Numbers &p) {
            std::size_t at = 0;
            const HybridAutomaton first = automaton(p, at), second = automaton(p, at);
            return ParallelHybridAutomaton("pha", {first, second}, {{}, {}});
        },
        b + ": parallelHybridAutomaton");
}

/// Systems, resets and level sets of expressions with random coefficients.
void expressions(Rng &rng, const std::string &b) {
    const auto f = [](const Numbers &p) {
        return [p](const Vars &x) {
            return Vars{Expr(p[0]) * x[0] + Expr(p[1]) * x[1] * x[1],
                        Expr(p[2]) * sin(x[0]) + Expr(p[3])};
        };
    };
    every_entry_counts(
        rng, 4, [&](const Numbers &p) { return NonlinearSys(f(p), 2); }, b + ": nonlinearSys");
    // a reset of three states with one input
    every_entry_counts(
        rng, 4,
        [](const Numbers &p) {
            return NonlinearReset(
                [p](const Vars &x, const Vars &u) {
                    return Vars{Expr(p[0]) * x[0] + u[0], Expr(p[1]) * x[1] * x[0] + Expr(p[2]),
                                Expr(p[3]) * cos(x[1])};
                },
                2, 1, 3);
        },
        b + ": nonlinearReset");
    // level sets: two constraints, their order swapped
    const auto level = [](const Numbers &p, bool swapped, CompOp second) {
        const Vars x{Expr::var(0), Expr::var(1)};
        const Expr g = Expr(p[0]) * x[0] * x[0] + Expr(p[1]) * x[1] - 1.0;
        const Expr h = Expr(p[2]) * x[1] * x[0] + Expr(p[3]);
        return swapped ? LevelSet({h, g}, 2, {second, CompOp::le})
                       : LevelSet({g, h}, 2, {CompOp::le, second});
    };
    // the order, a comparison, one constraint less and every coefficient
    const Numbers p = rng.uniform(4, 1.0, 9.0);
    const LevelSet a = level(p, false, CompOp::eq);
    check(a.isequal(level(p, true, CompOp::eq)), b + ": levelSet: the order of the constraints");
    check(!a.isequal(level(p, false, CompOp::le)), b + ": levelSet: another comparison");
    check(!a.isequal(LevelSet(a.equations()[0], 2, CompOp::le)), b + ": levelSet: one fewer");
    for (std::size_t i = 0; i < 4; ++i) {
        Numbers q = p;
        q[i] += 0.5;
        check(!a.isequal(level(q, false, CompOp::eq), 1e-9),
              b + ": levelSet: coefficient " + std::to_string(i) + " changed");
        q[i] = p[i] * (1.0 + 1e-13);
        check(a.isequal(level(q, false, CompOp::eq), 1e-9),
              b + ": levelSet: coefficient " + std::to_string(i) + " within tol");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(15);
        for (int k = 0; k < 2; ++k) {
            matrices(rng, b);
            expressions(rng, b);
        }
    });
    return test::finish("dynamics isequal property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
