// test_linear_sys_reach_standard_sound - alg::Standard with sound rounding for one system
//
// The steps on the lean backend against the expected values of CORALean's regression fixtures 12720
// to 12727 of LinearSys.reachStandardSoundFloat at nearest (two to ten states, with and without
// input, an output matrix, a Lyapunov weight, the orders 0 to 50, one step, a step size of zero):
// every set equal as a number. Then alg::Standard: its sets are those of the steps, the box as
// generators; they hold the ends of simulated trajectories; the order bounds the generators; a
// tensor in single precision and a batch keep the steps without sound rounding; a step size without
// an enclosure and sets that are not finite are refused; and a Lyapunov weight keeps the bound of
// the rounding errors small over a long horizon.

// Authors:       ---
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_reach_standard.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "adaptive_sound_testing.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_reach_standard_sound.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The fixtures ------------------------------------------------------------------------------------

/// The fixtures: the output sets against the expected ones.
void fixtures_agree() {
    test::ValueCount total;
    const std::vector<Json> fixtures = test::wire_fixtures("reach_standard_sound.jsonl");
    for (const Json &j : fixtures) {
        const Json &req = j["request"];
        const Json &expected = j["expected"];
        const test::StandardCase c{
            "fixture " + req["id"].text, test::wire_system(req),
            test::wire_weight(req),      test::wire_value(req["timeStep"].text),
            req["steps"].integer(),      int(req["zonotopeOrder"].integer())};
        const auto mine = test::standard_outputs(c);
        check(mine.has_value() == expected["ok"].boolean, c.name + ": computed by both or neither");
        if (!mine || !expected["ok"].boolean) {
            continue;
        }
        // every step: the set over it and at its end
        const std::vector<Json> &theirs = expected["steps"].items;
        check(mine->size() == theirs.size(), c.name + ": the same number of steps");
        test::ValueCount n;
        for (std::size_t k = 0; k < mine->size() && k < theirs.size(); ++k) {
            n((*mine)[k].interval, theirs[k]["timeInterval"]);
            n((*mine)[k].point, theirs[k]["timePoint"]);
        }
        check(n.wrong == 0, c.name + ": " + std::to_string(n.wrong) + " of " +
                                std::to_string(n.values) + " values differ");
        total.values += n.values;
    }
    check(fixtures.size() == 8 && total.values > 0, "eight fixtures were read");
    std::cout << fixtures.size() << " fixtures, " << total.values << " values equal\n";
}


// The algorithm -----------------------------------------------------------------------------------

/// A damped rotation with two inputs.
LinearSys aux_system() {
    return LinearSys(Tensor({{-0.5, 1.0}, {-1.0, -0.5}}), Tensor({{1.0, 0.0}, {0.5, 1.0}}));
}

/// Its problem: a box around (1, 0) and a varying input about (0.25, -0.5).
ReachProblem<> aux_problem() {
    ReachProblem<> p;
    p.initial_set = Zonotope(Tensor({1.0, 0.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));
    p.input_set = Zonotope(Tensor({0.25, -0.5}), Tensor({{0.25, 0.0}, {0.125, 0.25}}));
    p.t_final = 1.0;
    return p;
}

/// Whether Z is the host zonotope with its box as the last n generators.
bool aux_same(const Zonotope &Z, const VerifyZono &H) {
    const std::size_t n = H.c.size(), g = H.G.size();
    const std::vector<double> c = Z.center().data(), G = Z.generators().data();
    bool same = c == H.c && G.size() == (g + n) * n;
    for (std::size_t j = 0; same && j < g + n; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            const double x = j < g ? H.G[j][i] : (j - g == i ? H.r[i] : 0.0);
            same = same && G[j * n + i] == x;
        }
    }
    return same;
}

/// alg::Standard returns the sets of the steps, and the order bounds the varying input's
/// generators.
void algorithm_returns_the_steps() {
    const LinearSys sys = aux_system();
    const ReachProblem<> p = aux_problem();
    for (const int order : {1, 3, 50}) {
        const ReachSet<> R =
            sys.reach(p, alg::Standard{.time_step = 0.05, .zonotope_order = order});
        check(R.time_interval.size() == 20 && R.time_point.size() == 21, "20 steps");
        // the same steps on the host
        VerifyZonotopeStepper stepper(priv_verify_zono_system(sys, *p.initial_set, *p.input_set));
        const VerifyZonoStepCache *L = stepper.level(0.05, true);
        VerifyZonoState st = stepper.initial_state();
        const int64_t count = priv_standard_sound_count(order, 2);
        bool same = L != nullptr;
        for (std::size_t k = 0; same && k < 20; ++k) {
            const auto sets = priv_standard_sound_step(stepper, *L, count, st);
            same = sets && aux_same(R.time_interval[k], sets->interval) &&
                   aux_same(R.time_point[k + 1], sets->point) && int64_t(st.P.size()) <= count;
        }
        check(same, "the sets of the steps, order " + std::to_string(order));
    }
}

/// x(t) of the rotation from x0 for a constant input u, in closed form.
Tensor aux_solution(const LinearSys &sys, const Tensor &x0, const Tensor &u, double t) {
    const Tensor E = (sys.A() * t).expm();
    const Tensor rhs = (E - E.eye_like()).matmul(sys.B()->matmul(u.expand_dims(-1)));
    const Tensor inverse = Tensor({{-0.5, -1.0}, {1.0, -0.5}}) / 1.25; // of A
    return (E.matmul(x0.expand_dims(-1)) + inverse.matmul(rhs)).squeeze(-1);
}

/// The sets hold the solutions from the corners of the sets for constant inputs.
void sets_hold_the_solutions() {
    const LinearSys sys = aux_system();
    const ReachProblem<> p = aux_problem();
    const ReachSet<> R = sys.reach(p, alg::Standard{.time_step = 0.05, .zonotope_order = 2});
    for (int corner = 0; corner < 16; ++corner) {
        auto sign = [&](int bit) { return (corner >> bit) % 2 == 0 ? 1.0 : -1.0; };
        const Tensor x0({1.0 + 0.1 * sign(0), 0.1 * sign(1)});
        const Tensor u({0.25 + 0.25 * sign(2) + 0.125 * sign(3), -0.5 + 0.25 * sign(3)});
        for (std::size_t k = 0; k < 20; ++k) {
            const double t = 0.05 * double(k);
            check(R.time_point[k + 1].contains(aux_solution(sys, x0, u, t + 0.05)).all(),
                  "the set at the end holds the solution");
            check(R.time_interval[k].contains(aux_solution(sys, x0, u, t + 0.02)).all(),
                  "the set over the step holds the solution");
        }
    }
}


// The cases of the other steps --------------------------------------------------------------------

/// The steps serve one system in double precision only; a step size without an enclosure raises.
void what_is_served() {
    check(Tensor({1.0}).holds_host_doubles() &&
              !Tensor({1.0}).to(DType::float32).holds_host_doubles(),
          "single precision is not read as doubles");
    const LinearSys sys = aux_system();
    const ReachProblem<> p = aux_problem();
    check(priv_standard_sound_serves(sys, *p.initial_set, p.input_set), "one system is served");
    const LinearSys single(sys.A().to(DType::float32));
    const Zonotope X0f(p.initial_set->center().to(DType::float32),
                       p.initial_set->generators().to(DType::float32));
    check(!priv_standard_sound_serves(single, X0f, std::nullopt), "single precision is not");
    const Zonotope batch(Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor::zeros({2, 1, 2}));
    check(!priv_standard_sound_serves(sys, batch, std::nullopt), "a batch is not");
    // e^{A dt} of a step that is far too large
    const LinearSys fast(sys.A() * 1e300);
    ReachProblem<> one;
    one.initial_set = p.initial_set;
    one.t_final = 1.0;
    check(test::raises([&] { fast.reach(one, alg::Standard{.time_step = 1.0}); },
                       Error::reach_set_explosion),
          "a step size without an enclosure is refused");
    // e^{-10 t} is subnormal at t = 71: the sets are refused, not returned as NaN
    const LinearSys decay(Tensor({{-10.0}}));
    one.initial_set = Zonotope(Tensor({1.0}), Tensor({{0.1}}));
    one.t_final = 100.0;
    check(test::raises([&] { decay.reach(one, alg::Standard{.time_step = 0.1}); },
                       Error::reach_set_explosion),
          "a set that is not finite is refused");
}

/// With a Lyapunov weight the box of the errors stays small over a long horizon: 1000 steps.
void a_weight_bounds_the_errors() {
    ReachProblem<> p;
    p.initial_set = aux_problem().initial_set;
    p.t_final = 100.0;
    const LinearSys sys(Tensor({{-0.01, 1.0}, {-1.0, -0.01}}));
    const ReachSet<> R = sys.reach(p, alg::Standard{.time_step = 0.1});
    const std::vector<double> G = R.time_point.back().generators().data();
    check(G.size() == 8 && G[4] < 1e-9 && G[7] < 1e-9, "the box of the errors stays small");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    {
        const BackendScope lean("lean");
        fixtures_agree();
    }
    algorithm_returns_the_steps();
    sets_hold_the_solutions();
    what_is_served();
    a_weight_bounds_the_errors();
    return test::finish("linear_sys reach_standard_sound");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
