// test_linear_sys_reach_standard_sound - alg::Standard with sound rounding for one system
//
// The steps on the lean backend against the expected values of CORALean's regression fixtures 12720
// to 12727, 14400 to 14403 (the curvature from the speed), 14000 to 14002 and 14030 to 14032 of
// LinearSys.reachStandardSoundFloat at nearest (one to ten states, with and without input, an
// output matrix, a Lyapunov weight, the orders 0 to 50, one step, a step size of zero, states below
// the normal doubles): every set equal as a number. Then the option method of alg::Standard:
// automatic takes the sound steps for the data of the lean backend and the bits of CORA's
// recurrence elsewhere, sound takes them on eigen too, and what they cannot serve is refused. The
// sound sets hold the solutions, stay tight with a Lyapunov weight, go on where a state gets
// subnormal, and end in an error where a bound overflows.

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/linearSys/reach_standard_sound

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "adaptive_sound_testing.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/algorithms/standard_method.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_reach_standard_sound.h"
#include "dynamics/linear_sys/private/priv_standard_stepper.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <tuple>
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
            req["steps"].integer(),      int(req["zonotopeOrder"].integer()),
            test::wire_speed(req)};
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
    check(fixtures.size() == 18 && total.values > 0, "eighteen fixtures were read");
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

/// Whether two runs have the same sets, bit for bit.
bool aux_equal(const ReachSet<> &a, const ReachSet<> &b) {
    auto equal = [](const std::vector<Zonotope> &x, const std::vector<Zonotope> &y) {
        bool same = x.size() == y.size();
        for (std::size_t k = 0; same && k < x.size(); ++k) {
            same = x[k].center().data() == y[k].center().data() &&
                   x[k].generators().data() == y[k].generators().data();
        }
        return same;
    };
    return equal(a.time_interval, b.time_interval) && equal(a.time_point, b.time_point);
}

/// Whether the sets of `R` are those of the sound steps on the host, whose state keeps the order.
bool aux_sound_sets(const ReachSet<> &R, const LinearSys &sys, const ReachProblem<> &p, int order) {
    VerifyZonotopeStepper stepper(priv_verify_zono_system(sys, *p.initial_set, *p.input_set));
    const VerifyZonoStepCache *L = stepper.level(0.05, true);
    VerifyZonoState st = stepper.initial_state();
    const int64_t count = priv_standard_sound_count(order, 2);
    bool same = L != nullptr && R.time_interval.size() == 20 && R.time_point.size() == 21;
    for (std::size_t k = 0; same && k < 20; ++k) {
        const auto sets = priv_standard_sound_step(stepper, *L, count, st);
        same = sets && aux_same(R.time_interval[k], sets->interval) &&
               aux_same(R.time_point[k + 1], sets->point) && int64_t(st.P.size()) <= count;
    }
    return same;
}

/// The data of the lean backend get the sound steps by default, also while another backend is the
/// current one; method = sound gives the same sets on eigen.
void sound_steps_by_the_data_or_the_method() {
    std::optional<LinearSys> sys;
    ReachProblem<> p;
    {
        const BackendScope lean("lean");
        sys = aux_system();
        p = aux_problem();
    }
    for (const int order : {1, 3, 50}) {
        const std::string what = ", order " + std::to_string(order);
        const ReachSet<> R =
            sys->reach(p, alg::Standard{.time_step = 0.05, .zonotope_order = order});
        check(aux_sound_sets(R, *sys, p, order), "automatic on lean: the sound sets" + what);
        check(R.time_interval[0].center().computes_as_lean(), "the sets stay on lean" + what);
        const ReachSet<> E =
            aux_system().reach(aux_problem(), alg::Standard{.time_step = 0.05,
                                                            .zonotope_order = order,
                                                            .method = alg::StandardMethod::sound});
        check(!E.time_interval[0].center().computes_as_lean() && aux_equal(R, E),
              "sound on eigen: the same sets" + what);
    }
}

/// On the other backends the default is CORA's recurrence, bit for bit the steps of its stepper,
/// and so is method = cora; the lean backend has no matrix exponential for it.
void steps_of_cora_elsewhere(const std::string &b) {
    const LinearSys sys = aux_system();
    ReachProblem<> p = aux_problem();
    for (const bool with_input : {true, false}) {
        if (!with_input) {
            p.input_set.reset();
        }
        const alg::Standard options{.time_step = 0.05, .zonotope_order = 3};
        alg::StandardStepper<Zonotope> steps(sys, p, options);
        ReachSet<> S;
        S.time_point.push_back(steps.initial());
        while (auto step = steps.next()) {
            S.time_interval.push_back(*step->time_interval);
            S.time_point.push_back(step->time_point);
        }
        alg::Standard chosen = options;
        chosen.method = alg::StandardMethod::cora;
        check(aux_equal(sys.reach(p, options), S), b + ": automatic takes the steps of CORA");
        check(aux_equal(sys.reach(p, chosen), S), b + ": cora takes the steps of CORA");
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
    const ReachSet<> R = sys.reach(p, alg::Standard{.time_step = 0.05,
                                                    .zonotope_order = 2,
                                                    .method = alg::StandardMethod::sound});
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


// The limits --------------------------------------------------------------------------------------

/// Checks every refusal of the table; its `name` is here a part of the reason in the message.
void aux_refuses(const std::vector<test::Refusal> &calls) {
    for (const test::Refusal &r : calls) {
        check(test::raises([&r] { r.call(); }, r.id, r.name), r.what);
    }
}

/// What the sound steps cannot serve is refused with the reason, never run by the other steps.
void refuses_what_is_not_served(const std::string &b) {
    const alg::Standard sound{.time_step = 0.05, .method = alg::StandardMethod::sound};
    const LinearSys sys = aux_system();
    const ReachProblem<> p = aux_problem();
    // a batch, single precision and a polynomial zonotope
    ReachProblem<> batch, single;
    batch.initial_set = Zonotope(Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor::zeros({2, 1, 2}));
    single.initial_set = Zonotope(p.initial_set->center().to(DType::float32),
                                  p.initial_set->generators().to(DType::float32));
    batch.t_final = single.t_final = 1.0;
    const LinearSys single_sys(sys.A().to(DType::float32));
    const ReachProblem<PolyZonotope> poly{.initial_set = PolyZonotope(*p.initial_set),
                                          .t_final = 1.0};
    // both options name the steps
    alg::Standard twice = sound;
    twice.linear_step = alg::LinearStep::coralean;
    aux_refuses({
        {b + ": a batch", [&] { sys.reach(batch, sound); }, Error::not_supported, "batch"},
        {b + ": single precision", [&] { single_sys.reach(single, sound); }, Error::not_supported,
         "double precision"},
        {b + ": a polynomial zonotope", [&] { sys.reach(poly, sound); }, Error::not_supported,
         "zonotopes only"},
        {b + ": linear_step = coralean", [&] { sys.reach(p, twice); }, Error::wrong_value,
         "linear_step"},
        {b + ": init_reach",
         [&] { sys.init_reach(*p.initial_set, std::nullopt, std::nullopt, sound); },
         Error::not_supported, "method = cora"},
    });
}

/// On the lean backend: a batch has neither steps, method = cora has no matrix exponential, a step
/// size without an enclosure and a state that overflows are refused.
void refuses_on_lean() {
    const BackendScope lean("lean");
    const LinearSys sys = aux_system();
    const ReachProblem<> p = aux_problem();
    ReachProblem<> batch;
    batch.initial_set = Zonotope(Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor::zeros({2, 1, 2}));
    batch.t_final = 1.0;
    const LinearSys fast(sys.A() * 1e300);
    ReachProblem<> one;
    one.initial_set = p.initial_set;
    one.t_final = 1.0;
    // the state e^{8 t} overflows at t = 89
    const LinearSys grows(Tensor({{8.0, 0.0}, {0.0, -1.0}}));
    ReachProblem<> late;
    late.initial_set = p.initial_set;
    late.t_final = 100.0;
    const alg::Standard step{.time_step = 0.1};
    aux_refuses({
        {"a batch on lean", [&] { sys.reach(batch, step); }, Error::not_supported, "batch"},
        {"cora on lean",
         [&] {
             sys.reach(p, alg::Standard{.time_step = 0.1, .method = alg::StandardMethod::cora});
         },
         Error::special_error, "no expm"},
        {"a step size without an enclosure",
         [&] { fast.reach(one, alg::Standard{.time_step = 1.0}); }, Error::reach_set_explosion,
         "time step"},
        {"a state that overflows", [&] { grows.reach(late, step); }, Error::reach_set_explosion,
         "coralean"},
    });
}

/// A state that decays below the normal doubles, e^{-10 t} from t = 71, has sets up to the end,
/// alone and beside a slow one: half of a subnormal value was no number.
void decayed_states_have_sets() {
    const BackendScope lean("lean");
    ReachProblem<> p;
    p.initial_set = Zonotope(Tensor({1.0}), Tensor({{0.1}}));
    p.t_final = 100.0;
    const alg::Standard step{.time_step = 0.1};
    const ReachSet<> one = LinearSys(Tensor({{-10.0}})).reach(p, step);
    check(one.time_interval.size() == 1000 &&
              one.time_interval.back().interval().contains(Tensor({0.0})).all() &&
              one.time_interval.back().interval().sup().item() < 1e-300,
          "x' = -10 x until t = 100");
    p.initial_set = Zonotope(Tensor({1.0, 1.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));
    p.t_final = 10.0;
    const LinearSys two(Tensor({{-1.0, 0.0}, {0.0, -100.0}}));
    const Interval last = two.reach(p, step).time_interval.back().interval();
    const std::vector<double> lo = last.inf().data(), hi = last.sup().data();
    check(lo[0] <= 0.9 * std::exp(-10.0) && hi[0] >= 1.1 * std::exp(-9.9) && hi[0] < 1e-4 &&
              lo[1] <= 0.0 && hi[1] >= 0.0 && hi[1] < 1e-4,
          "a fast and a slow state until t = 10");
}

/// Where e^{tA} does not decay a weight with a growth bounds the errors: at the end of a long
/// horizon the sets of a rotation, a double integrator and an oscillator are as wide as the exact
/// ones, whose radii are |e^{tA}| r. Without it they are wider by 1e16 and more.
void undamped_systems_stay_tight() {
    ReachProblem<> p;
    p.initial_set = Zonotope(Tensor({1.0, 0.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));
    for (const auto &[what, A, t_final, dt] :
         {std::tuple{"a rotation", Tensor({{0.0, 1.0}, {-1.0, 0.0}}), 100.0, 0.1},
          std::tuple{"a double integrator", Tensor({{0.0, 1.0}, {0.0, 0.0}}), 100.0, 0.1},
          std::tuple{"an oscillator", Tensor({{0.0, 1.0}, {-100.0, 0.0}}), 10.0, 0.01}}) {
        p.t_final = t_final;
        const ReachSet<> R = LinearSys(A).reach(
            p, alg::Standard{.time_step = dt, .method = alg::StandardMethod::sound});
        const Interval last = R.time_point.back().interval();
        const Tensor E = (A * t_final).expm();
        const std::vector<double> got = (last.sup() - last.inf()).data();
        const std::vector<double> exact = (E.abs().sum(-1) * 0.2).data();
        for (std::size_t i = 0; i < 2; ++i) {
            check(got[i] >= exact[i] * (1 - 1e-9) && got[i] <= exact[i] * (1 + 1e-6),
                  std::string(what) + ": the width " + std::to_string(got[i]) + ", exact " +
                      std::to_string(exact[i]));
        }
    }
}

/// With a Lyapunov weight the box of the errors stays small over a long horizon: 1000 steps.
void a_weight_bounds_the_errors() {
    const BackendScope lean("lean");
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
    sound_steps_by_the_data_or_the_method();
    sets_hold_the_solutions();
    test::for_each_backend([](const std::string &b) {
        steps_of_cora_elsewhere(b);
        refuses_what_is_not_served(b);
    });
    refuses_on_lean();
    decayed_states_have_sets();
    undamped_systems_stay_tight();
    a_weight_bounds_the_errors();
    return test::finish("linear_sys reach_standard_sound");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
