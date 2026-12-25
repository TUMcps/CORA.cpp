// test_lean_location_check_flow - checkFlow against the CORALean oracle
//
// The sets whose flow may leave through a hyperplane.
// A set is dropped only if the flow at the center of its projection onto the hyperplane and the
// upper bound of the flow set along the normal are both not positive (`location.checkFlow`), with
// the input set B U + c. The normal is the unit outward normal the caller chose.
// A nonlinear flow against polytopes and level sets, with inputs and split sets, is compared with
// `location.guardInward`.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6
// Written:       09-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: hybridDynamics/@location/checkFlow.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/location.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<tensor::Expr>;

/// The set at the origin of radius 0.5 against the guard x_1 = 0 of the invariant x_1 <= top
/// under x' = f: kept by checkFlow exactly where the oracle does not certify the flow inward.
template <class F>
void aux_inward(const std::string &name, const F &f, double top, bool inward) {
    const NonlinearSys sys(
        [f](const std::vector<tensor::Expr> &x, const std::vector<tensor::Expr> &) { return f(x); },
        2, 0);
    const Polytope invariant(Tensor::from_data({1.0, 0.0}, {1, 2}), Tensor::from_data({top}, {1}));
    const Polytope guard(Tensor::zeros({0, 2}), Tensor::zeros({0}),
                         Tensor::from_data({1.0, 0.0}, {1, 2}), Tensor::zeros({1}));
    const Location loc("l", invariant, {}, sys);
    const Zonotope Z(Tensor({0.0, 0.0}), Tensor::eye(2) * 0.5);
    const Zonotope none(Tensor::zeros({1}), Tensor::zeros({0, 1}));
    const bool mine = !priv_check_flow(loc, guard, {Set(Z)}, none).empty();
    const bool theirs = lean::Location::guard_inward(sys, invariant, guard, {Z}).at(0);
    test::check(mine == !theirs, name + ": as the oracle");
    test::check(mine != inward, name + ": kept unless inward");
}

/// The guards of a nonlinear flow and the orientation of a hyperplane by a row of the invariant.
void aux_guards() {
    const auto constant = [](double a) {
        return [a](const Vars &x) { return Vars{0 * x[0] + a, 0 * x[1]}; };
    };
    // into the invariant, out of it, out slowly, and along x_2, which changes sign on the guard
    aux_inward("inward", constant(-1.0), 0.0, true);
    aux_inward("outward", constant(1.0), 0.0, false);
    aux_inward("slowly outward", constant(0.25), 0.0, false);
    aux_inward("both ways", [](const Vars &x) { return Vars{x[1], 0 * x[1]}; }, 0.0, false);
    // an invariant that reaches beyond the guard bounds neither side of it
    aux_inward("loose invariant", constant(-1.0), 0.25, false);
    // a linear flow: the normal is oriented by the invariant row x_1 <= 0, not by x_1 <= 0.25
    const Tensor A = Tensor::zeros({2, 2}), c = Tensor::from_data({-1.0, 0.0}, {2});
    const Tensor normal({{1.0}, {0.0}});
    const Polytope guard(Tensor::zeros({0, 2}), Tensor::zeros({0}), normal.matrix_transpose(),
                         Tensor::zeros({1}));
    const std::vector<Set> on{Set(Zonotope(Tensor({0.0, 0.0}), Tensor::eye(2) * 0.5))};
    const Zonotope none(Tensor::zeros({2}), Tensor::zeros({0, 2}));
    for (const double top : {0.0, 0.25}) {
        const Polytope invariant(normal.matrix_transpose(), Tensor::from_data({top}, {1}));
        const Location loc("l", invariant, {}, LinearSys(A, Tensor::zeros({2, 2})), c);
        const auto theirs = lean::Location::guard_orient(invariant, normal, 0.0);
        test::check(theirs.has_value() == (top == 0.0), "guardOrient: a row certifies the side");
        // without a side every set stays
        const bool kept = !priv_check_flow(loc, guard, on, priv_state_input(loc, none)).empty();
        test::check(kept == !theirs.has_value(), "checkFlow: dropped only with a side");
    }
}

/// A level set guard: whether the flow f of (x1, x2) and the input points into the invariant on Z
/// split to the depth, as the oracle's guardInward and as expected (none: the oracle decides).
struct RegionCase {
    std::string name;
    std::function<Vars(const Vars &, const Vars &)> f;
    Region invariant, guard;
    Zonotope Z;
    std::optional<bool> inward = std::nullopt;
    std::optional<Zonotope> U = std::nullopt;
    int depth = 0;
};

bool aux_region(const RegionCase &c) {
    const NonlinearSys sys(c.f, 2, c.U ? 1 : 0);
    const bool mine = priv_flow_inward(c.invariant, sys, c.U, c.guard, c.Z, c.depth);
    const bool theirs =
        lean::Location::guard_inward(sys, c.invariant, c.guard, {c.Z}, c.depth, c.U).at(0);
    test::check(mine == theirs, c.name + ": as the oracle");
    test::check(!c.inward || mine == *c.inward, c.name + ": inward or not");
    return mine;
}

/// The constraints of an invariant and a guard that bound one function from opposite sides, in
/// every way to write them, and those that do not; the flow with an input, and undefined.
void aux_level_sets(test::oracle::Random &rnd) {
    using sets::CompOp;
    using tensor::Expr;
    // the unit circle, a box that meets it at (1, 0), and the flows in, out and past it
    const Expr x1 = Expr::var(0), g = pow(x1, 2) + pow(Expr::var(1), 2) - 1.0;
    const Zonotope Z(Tensor({1.0, 0.0}), Tensor::eye(2) * 0.125);
    const auto in = [](const Vars &x, const Vars &) { return Vars{-x[0], -x[1]}; };
    const auto out = [](const Vars &x, const Vars &) { return Vars{x[0], x[1]}; };
    const auto along = [](const Vars &x, const Vars &) { return Vars{-x[1], x[0]}; };
    const auto pushed = [](const Vars &x, const Vars &u) { return Vars{u[0] - x[0], -x[1]}; };
    const auto undefined = [](const Vars &x, const Vars &) { return Vars{-1.0 / x[1], -x[1]}; };
    const LevelSet disc(g, 2, CompOp::le), outside(-g, 2, CompOp::le), circle(g, 2, CompOp::eq),
        flipped(-g, 2, CompOp::eq);
    const auto input = [](double r) { return Zonotope(Tensor({0.0}), Tensor({{r}})); };
    const Polytope half(Tensor({{1.0, 0.0}}), Tensor::from_data({1.0}, {1}));
    // the invariant is the disc
    for (const RegionCase &c : std::vector<RegionCase>{
             {"disc, in", in, disc, circle, Z, true},
             {"disc, out", out, disc, circle, Z, false},
             {"disc, along", along, disc, circle, Z, false},
             {"disc, the circle negated", in, disc, flipped, Z, true},
             {"disc, the guard an inequality", in, disc, outside, Z, true},
             // the invariant outside of the circle, and the circle itself
             {"outside, out", out, outside, circle, Z, true},
             {"outside, in", in, outside, circle, Z, false},
             {"outside, the circle negated", out, outside, flipped, Z, true},
             {"outside, the guard an inequality", out, outside, disc, Z, true},
             {"on the circle, in", in, circle, circle, Z, true},
             {"on the circle, out", out, circle, circle, Z, true},
             {"on the circle, along", along, circle, circle, Z, false},
             // the guard bounds the function from the same side, or bounds another function
             {"the same side", in, disc, disc, Z, false},
             {"another function", in, disc, LevelSet(2.0 * g, 2, CompOp::eq), Z, false},
             {"strict", in, LevelSet(g, 2, CompOp::lt), circle, Z, true},
             // several constraints: the one that decides is the second of either
             {"a second constraint of the guard", in, disc,
              LevelSet({x1 - 2.0, g}, 2, {CompOp::le, CompOp::eq}), Z, true},
             {"a second constraint of the invariant", in,
              LevelSet({x1 - 2.0, g}, 2, {CompOp::le, CompOp::le}), circle, Z, true},
             // a level set against a polytope has no common function
             {"a polytope as the invariant", in, half, circle, Z, false},
             {"a polytope as the guard", in, disc, half, Z, false},
             // off the guard no state crosses it, whatever the flow
             {"inside of the disc", out, disc, circle,
              Zonotope(Tensor({0.25, 0.0}), Tensor::eye(2) * 0.125), true},
             {"undefined on the set", undefined, disc, circle, Z, false},
             {"a small input", pushed, disc, circle, Z, true, input(0.125)},
             {"a large input", pushed, disc, circle, Z, false, input(2.0)}}) {
        aux_region(c);
    }
    // sets anywhere at the circle, whole and split, under a flow that turns and shrinks
    const auto spiral = [](const Vars &x, const Vars &) {
        return Vars{x[1] - 0.5 * x[0], -x[0] - 0.5 * x[1]};
    };
    int inward = 0, total = 0;
    for (int trial = 0; trial < 12; ++trial) {
        const double angle = rnd.uniform(0.0, 6.0), r = rnd.uniform(0.05, 0.5);
        const Zonotope S(Tensor({std::cos(angle), std::sin(angle)}), rnd.matrix(3, 2) * r);
        for (const int depth : {0, 1, 3}) {
            inward +=
                aux_region({"spiral " + std::to_string(trial) + " depth " + std::to_string(depth),
                            spiral, disc, circle, S, std::nullopt, std::nullopt, depth})
                    ? 1
                    : 0;
            ++total;
        }
    }
    test::check(inward > 0 && inward < total, "spiral: both answers");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("location.checkFlow", [](test::oracle::Random &rnd) {
        aux_guards();
        int kept = 0, total = 0;
        for (const int64_t n : {2, 3}) {
            for (int trial = 0; trial < 6; ++trial) {
                // a flow with an input and a constant, and a hyperplane x'n = d with a unit normal
                const Tensor A = rnd.matrix(n, n), B = rnd.matrix(n, 2), c = rnd.vector(n);
                const Zonotope U = rnd.zonotope(2, 2);
                Tensor normal = rnd.vector(n);
                normal = normal / normal.square().sum().sqrt().item();
                const double d = rnd.uniform(-1, 1);
                const Location loc("l", Polytope::inf(n), {}, LinearSys(A, B), c.squeeze(-1));
                std::vector<Zonotope> sets;
                std::vector<Set> reach;
                for (int k = 0; k < 6; ++k) {
                    sets.push_back(rnd.zonotope(n, n + 2));
                    reach.emplace_back(sets.back());
                }
                const Zonotope V = priv_state_input(loc, U);
                std::vector<int64_t> mine, theirs;
                // the steps of one set at a time: a hyperplane through the set carries its flow
                for (std::size_t k = 0; k < sets.size(); ++k) {
                    if (!priv_check_flow_outward(loc, normal, d, {reach[k]}, V).empty()) {
                        mine.push_back(int64_t(k));
                    }
                }
                theirs = lean::Location::check_flow({A, B, c, U}, normal, d, sets);
                test::oracle::check(mine, theirs);
                kept += int(theirs.size());
                total += int(sets.size());
            }
        }
        test::check(kept > 0 && kept <= total, "location.checkFlow: some sets are kept");
        // x_1' = x_2 on x_1 = 0: no flow at the center, x_2 up to 0.25 crosses slowly: kept
        const Tensor A({{0.0, 1.0}, {0.0, 0.0}}), B = Tensor::zeros({2, 2});
        const Tensor c = Tensor::zeros({2, 1}), normal({{1.0}, {0.0}});
        const Zonotope U(Tensor({0.0, 0.0}), Tensor::zeros({1, 2}));
        const Location slow("l", Polytope::inf(2), {}, LinearSys(A, B), c.squeeze(-1));
        const std::vector<Zonotope> on{Zonotope(Tensor({0.0, 0.0}), Tensor::eye(2) * 0.25)};
        const std::vector<Set> one{Set(on.front())};
        const bool mine =
            !priv_check_flow_outward(slow, normal, 0.0, one, priv_state_input(slow, U)).empty();
        const std::vector<int64_t> theirs =
            lean::Location::check_flow({A, B, c, U}, normal, 0.0, on);
        test::oracle::check(mine ? std::vector<int64_t>{0} : std::vector<int64_t>{}, theirs);
        test::check(mine, "location.checkFlow: the slow crossing is kept");
        // a rotation at (0, 1): the flow at the center points back, so the set is dropped
        const Tensor R({{0.0, -1.0}, {1.0, 0.0}});
        const Location turn("l", Polytope::inf(2), {}, LinearSys(R, B), c.squeeze(-1));
        const std::vector<Zonotope> above{Zonotope(Tensor({0.0, 1.0}), Tensor::eye(2) * 0.02)};
        const std::vector<Set> single{Set(above.front())};
        const bool kept_above =
            !priv_check_flow_outward(turn, normal, 0.0, single, priv_state_input(turn, U)).empty();
        test::oracle::check(kept_above ? std::vector<int64_t>{0} : std::vector<int64_t>{},
                            lean::Location::check_flow({R, B, c, U}, normal, 0.0, above));
        test::check(!kept_above, "location.checkFlow: the set of an inward flow is dropped");
    });
    test::oracle::run("location.guardInward",
                      [](test::oracle::Random &rnd) { aux_level_sets(rnd); });
    return test::finish("lean location checkFlow");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
