// test_linear_sys_reach_standard_sound - alg::Standard by the proven steps
//
// The steps on the lean backend against the expected values of CORALean's regression fixtures 12720
// to 12727, 14400 to 14403 (the curvature from the speed), 14000 to 14002 and 14030 to 14032 of
// LinearSys.reachStandardSoundFloat at nearest (one to ten states, with and without input, an
// output matrix, a Lyapunov weight, the orders 0 to 50, one step, a step size of zero, states below
// the normal doubles): every set equal as a number. Then alg::Standard: these steps for one system
// on every backend (the bits on lean, up to rounding on the others), for batches against single
// runs, with input sets too, and in single precision; the recurrence, with one warning, for a
// polynomial zonotope. The proven sets hold the solutions, stay tight with a Lyapunov weight, go on
// where a state gets subnormal, and end in an error where a bound overflows.

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/linearSys/reach_standard_sound

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "adaptive_sound_testing.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/message.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/within_tol.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_reach_standard_sound.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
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

/// How far the sets of a backend may be from the lean ones, absolute or relative: lean has its
/// bits. The others sum in another order: an entry is off by less than (terms) x (steps) units in
/// the last place of 2.2e-16, here below 100 x 20 with numbers of size one.
double aux_rounding(const std::string &b) { return b == "lean" ? 0.0 : 1e-12; }

/// Whether two tensors have one shape and values within the tolerance.
bool aux_near(const Tensor &a, const Tensor &b, double tol) {
    const std::vector<double> x = a.data(), y = b.data();
    bool near = a.shape() == b.shape();
    for (std::size_t i = 0; near && i < x.size(); ++i) {
        near = within_tol(x[i], y[i], tol);
    }
    return near;
}

/// Whether Z is the host zonotope with its box as the last n generators.
bool aux_same(const Zonotope &Z, const VerifyZono &H, double tol) {
    const std::size_t n = H.c.size(), g = H.G.size();
    std::vector<double> G;
    for (const std::vector<double> &row : H.G) {
        G.insert(G.end(), row.begin(), row.end());
    }
    G.resize((g + n) * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        G[(g + i) * n + i] = H.r[i];
    }
    return aux_near(Z.center(), Tensor::from_data(H.c, {int64_t(n)}), tol) &&
           aux_near(Z.generators(), Tensor::from_data(G, {int64_t(g + n), int64_t(n)}), tol);
}

/// Whether two runs have the same sets within the tolerance.
bool aux_equal(const ReachSet<> &a, const ReachSet<> &b, double tol) {
    auto equal = [&](const std::vector<Zonotope> &x, const std::vector<Zonotope> &y) {
        bool same = x.size() == y.size();
        for (std::size_t k = 0; same && k < x.size(); ++k) {
            same = aux_near(x[k].center(), y[k].center(), tol) &&
                   aux_near(x[k].generators(), y[k].generators(), tol);
        }
        return same;
    };
    return equal(a.time_interval, b.time_interval) && equal(a.time_point, b.time_point);
}

/// Whether the sets of `R` are those of the sound steps on the host, whose state keeps the order.
bool aux_sound_sets(const ReachSet<> &R, const LinearSys &sys, const ReachProblem<> &p, int order,
                    double tol) {
    VerifyZonotopeStepper stepper(priv_verify_zono_system(sys, *p.initial_set, *p.input_set));
    const VerifyZonoStepCache *L = stepper.level(0.05, true);
    VerifyZonoState st = stepper.initial_state();
    const int64_t count = priv_standard_sound_count(order, 2);
    bool same = L != nullptr && R.time_interval.size() == 20 && R.time_point.size() == 21;
    for (std::size_t k = 0; same && k < 20; ++k) {
        const auto sets = priv_standard_sound_step(stepper, *L, count, st);
        same = sets && aux_same(R.time_interval[k], sets->interval, tol) &&
               aux_same(R.time_point[k + 1], sets->point, tol) && int64_t(st.P.size()) <= count;
    }
    return same;
}

/// Every backend takes the proven steps: the bits of the host steps on lean, else their rounding.
void proven_steps_on_every_backend(const std::string &b) {
    const LinearSys sys = aux_system();
    const ReachProblem<> p = aux_problem();
    for (const int order : {1, 3, 50}) {
        const std::string what = b + ", order " + std::to_string(order);
        const ReachSet<> R =
            sys.reach(p, alg::Standard{.time_step = 0.05, .zonotope_order = order});
        check(R.proven && aux_sound_sets(R, sys, p, order, aux_rounding(b)),
              what + ": the proven sets");
    }
}

/// A dense system of 30 states with a constant and a varying input.
ReachSet<> aux_dense_sets() {
    Rng rng(30);
    std::vector<double> A = rng.normal(900, 0.1);
    for (std::size_t i = 0; i < 30; ++i) {
        A[31 * i] -= 1.0;
    }
    const LinearSys sys(Tensor::from_data(A, {30, 30}),
                        Tensor::from_data(rng.normal(60, 0.1), {30, 2}));
    const Zonotope X0(Tensor::from_data(rng.normal(30, 1.0), {30}), sys.A().eye_like(30) * 0.1);
    const Zonotope U(Tensor::from_data({0.3, -0.2}, {2}),
                     Tensor::from_data({0.1, 0, 0, 0.1}, {2, 2}));
    ReachProblem<> p;
    p.initial_set = X0;
    p.input_set = U;
    p.t_final = 1.0;
    return sys.reach(p, alg::Standard{.time_step = 0.05, .zonotope_order = 10});
}

/// A dense system on every backend against lean, up to rounding.
void dense_sets_on_every_backend(const std::string &b) {
    // on lean first
    const ReachSet<> lean = [] {
        const BackendScope scope("lean");
        return aux_dense_sets();
    }();
    const ReachSet<> R = aux_dense_sets();
    check(R.proven && lean.proven && aux_equal(R, lean, aux_rounding(b)),
          b + ": the sets of the lean backend");
}

/// A step whose series are refused (||A|| dt = 80) takes substeps; one that 2^16 substeps do not
/// reach raises.
void stiff_steps_take_substeps(const std::string &b) {
    const LinearSys sys(Tensor({{-800.0}}));
    ReachProblem<> p;
    p.initial_set = Zonotope(Tensor({1.0}), Tensor({{0.1}}));
    p.t_final = 0.1;
    const ReachSet<> R = sys.reach(p, alg::Standard{.time_step = 0.1});
    const Zonotope &end = R.time_point.back();
    const double c = end.center().data()[0];
    double radius = 0;
    for (const double g : end.generators().data()) {
        radius += std::abs(g);
    }
    check(R.proven && std::isfinite(c) && std::isfinite(radius) &&
              std::abs(c - std::exp(-80.0)) <= radius,
          b + ": the substeps enclose e^-80");
    // ||A|| time_step = 80000 is above 2^16: refused
    p.t_final = 100.0;
    bool raised = false;
    try {
        sys.reach(p, alg::Standard{.time_step = 100.0});
    } catch (const std::exception &) {
        raised = true;
    }
    check(raised, b + ": a step past the substeps raises");
}

/// Single precision takes the proven steps: the sets of double precision up to its rounding, of its
/// own dtype.
void single_precision_takes_the_steps(const std::string &b) {
    const LinearSys sys = aux_system();
    const LinearSys single(sys.A().to(DType::float32), sys.B()->to(DType::float32));
    ReachProblem<> p = aux_problem();
    auto to_single = [](const Zonotope &Z) {
        return Zonotope(Z.center().to(DType::float32), Z.generators().to(DType::float32));
    };
    ReachProblem<> q = p;
    q.initial_set = to_single(*p.initial_set);
    q.input_set = to_single(*p.input_set);
    for (const int order : {2, 50}) {
        const alg::Standard options{.time_step = 0.05, .zonotope_order = order};
        const ReachSet<> D = sys.reach(p, options), F = single.reach(q, options);
        bool close = F.proven && F.time_interval.size() == 20;
        for (std::size_t k = 0; close && k < 20; ++k) {
            const Zonotope &Z = F.time_interval[k];
            close =
                Z.center().dtype() == DType::float32 && Z.generators().dtype() == DType::float32;
            // the box in every direction of the axes and one that is not
            for (const Tensor &d : {Tensor({1.0, 0.0}), Tensor({0.0, 1.0}), Tensor({0.6, -0.8})}) {
                const double wide = Z.support_function(d.to(DType::float32)).item(),
                             want = D.time_interval[k].support_function(d).item();
                close = close && std::abs(wide - want) < 2e-5;
            }
        }
        check(close, b + ": single precision, order " + std::to_string(order));
    }
}

/// The recurrence of a polynomial zonotope warns, once in a process; a zonotope never does.
void the_recurrence_warns_once() {
    std::vector<std::string> told;
    const WarningHandler previous =
        set_warning_handler([&](const Message &m) { told.push_back(m.text); });
    const LinearSys sys(aux_system().A());
    const alg::Standard options{.time_step = 0.05};
    ReachProblem<> one = aux_problem();
    one.input_set = std::nullopt;
    ReachProblem<PolyZonotope> poly;
    poly.initial_set = PolyZonotope(*one.initial_set);
    poly.t_final = one.t_final;
    // the proven steps first, then twice the recurrence
    check(sys.reach(one, options).proven && told.empty(), "the proven steps do not warn");
    for (int i = 0; i < 2; ++i) {
        check(!sys.reach(poly, options).proven, "a polynomial zonotope is not proven");
    }
    set_warning_handler(previous);
    check(told.size() == 1 &&
              told[0].find("do not take a polynomial zonotope") != std::string::npos,
          "one warning");
}

/// The sets of a batch, as values per step: the center, the generators that are not zero, and the
/// box; the generators that left in some members only are zeros in the batch.
std::vector<double> aux_member(const ReachSet<> &R, std::size_t k, bool interval) {
    const Zonotope &Z = interval ? R.time_interval[k] : R.time_point[k + 1];
    const int64_t n = Z.dim(), box = Z.generators().size(-2) - n;
    std::vector<double> out = Z.center().data();
    const std::vector<double> G = Z.generators().data();
    for (int64_t g = 0; g < box + n; ++g) {
        const auto row = G.begin() + g * n;
        if (g >= box || std::any_of(row, row + n, [](double x) { return x != 0; })) {
            out.insert(out.end(), row, row + n);
        }
    }
    return out;
}

/// Member i of a batch with one axis.
ReachSet<> aux_take(const ReachSet<> &R, int64_t i) {
    auto one = [&](const Zonotope &Z) {
        return Zonotope(Z.center().take({i}, 0).squeeze(0), Z.generators().take({i}, 0).squeeze(0));
    };
    ReachSet<> out;
    for (const Zonotope &Z : R.time_interval) {
        out.time_interval.push_back(one(Z));
    }
    for (const Zonotope &Z : R.time_point) {
        out.time_point.push_back(one(Z));
    }
    return out;
}

/// Batches of systems, initial sets and input sets, each of them or all, against single runs.
void batches_against_single_runs(const std::string &b) {
    const int64_t members = 4, n = 3;
    Rng rng(9);
    auto draw = [&](const Shape &shape, double scale) {
        return Tensor::from_data(rng.normal(std::size_t(shape.numel()), scale), shape);
    };
    // systems of other norms, so of other orders
    const Tensor sizes = Tensor::from_data({0.01, 0.3, 1.0, 8.0}, {members, 1, 1});
    const Tensor A = draw({members, n, n}, 1.0).multiply(sizes), B = draw({n, 2}, 0.5);
    const Zonotope X(draw({members, n}, 1.0), draw({members, 2, n}, 0.1));
    // input generators along an axis of the input space, one of them zero in a member
    const Tensor Gu = draw({members, 2, 2}, 0.1).multiply(Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const Zonotope U(draw({members, 2}, 0.2),
                     Gu.multiply(Tensor::from_data({1, 1, 0, 1, 1, 1, 1, 1}, {members, 2, 1})));
    auto of = [](const Zonotope &Z, int64_t i) {
        return Zonotope(Z.center().take({i}, 0).squeeze(0), Z.generators().take({i}, 0).squeeze(0));
    };
    auto run = [&](const Tensor &matrix, const Zonotope &start, const Zonotope &input) {
        ReachProblem<> p;
        p.initial_set = start;
        p.input_set = input;
        p.t_final = 0.6;
        return LinearSys(matrix, B).reach(p, alg::Standard{.time_step = 0.05, .zonotope_order = 4});
    };
    // which of the three have a batch: bit 0 the systems, bit 1 the initial sets, bit 2 the inputs
    const double tol = b == "lean" ? 0.0 : 1e-10;
    for (int which = 1; which < 8; ++which) {
        auto A_of = [&](int64_t i) { return A.take({i}, 0).squeeze(0); };
        const bool a = which % 2 == 1, x = which / 2 % 2 == 1, u = which / 4 == 1;
        const ReachSet<> all = run(a ? A : A_of(1), x ? X : of(X, 1), u ? U : of(U, 1));
        const std::string what = b + ": batch " + std::to_string(which);
        check(all.proven && all.time_interval.size() == 12, what + " is proven");
        for (int64_t i = 0; i < members; ++i) {
            const ReachSet<> one = run(A_of(a ? i : 1), of(X, x ? i : 1), of(U, u ? i : 1));
            const ReachSet<> mine = aux_take(all, i);
            bool same = true;
            for (std::size_t k = 0; k < 12; ++k) {
                for (const bool interval : {true, false}) {
                    const std::vector<double> p = aux_member(mine, k, interval),
                                              q = aux_member(one, k, interval);
                    same = same && p.size() == q.size();
                    for (std::size_t e = 0; same && e < p.size(); ++e) {
                        same = std::abs(p[e] - q[e]) <= tol * std::max(1.0, std::abs(q[e]));
                    }
                }
            }
            check(same, what + ", member " + std::to_string(i) + ": the sets of the single run");
        }
    }
}

/// A member without an enclosure is named.
void a_batch_names_the_member() {
    const Tensor A = Tensor::from_data({-1, 0, 0, -1, 1e200, 1e200, 1e200, 1e200}, {2, 2, 2});
    ReachProblem<> p = aux_problem();
    p.input_set = std::nullopt;
    check(test::raises([&] { (void)LinearSys(A).reach(p, alg::Standard{.time_step = 0.05}); },
                       Error::reach_set_explosion, "(member 1 of the batch)"),
          "the member without an enclosure is named");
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


// The limits --------------------------------------------------------------------------------------

/// Checks every refusal of the table; its `name` is here a part of the reason in the message.
void aux_refuses(const std::vector<test::Refusal> &calls) {
    for (const test::Refusal &r : calls) {
        check(test::raises([&r] { r.call(); }, r.id, r.name), r.what);
    }
}

/// A polynomial zonotope takes CORA's recurrence.
void polynomial_zonotopes(const std::string &b) {
    const LinearSys sys = aux_system();
    const ReachProblem<PolyZonotope> poly{.initial_set = PolyZonotope(*aux_problem().initial_set),
                                          .t_final = 1.0};
    const alg::Standard options{.time_step = 0.05};
    check(sys.reach(poly, options).time_interval.size() == 20, b + ": a polynomial zonotope");
}

/// On the lean backend a step size without an enclosure and a state that overflows are refused.
void refuses_on_lean() {
    const BackendScope lean("lean");
    const LinearSys sys = aux_system();
    const ReachProblem<> p = aux_problem();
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
        {"a step size without an enclosure",
         [&] { fast.reach(one, alg::Standard{.time_step = 1.0}); }, Error::reach_set_explosion,
         "time_step"},
        {"a state that overflows", [&] { grows.reach(late, step); }, Error::reach_set_explosion,
         "t_final"},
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
        const ReachSet<> R = LinearSys(A).reach(p, alg::Standard{.time_step = dt});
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
    // the box is behind the two generators of the initial set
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
        proven_steps_on_every_backend("lean");
        batches_against_single_runs("lean");
    }
    the_recurrence_warns_once();
    sets_hold_the_solutions();
    test::for_each_backend([](const std::string &b) {
        stiff_steps_take_substeps(b);
        proven_steps_on_every_backend(b);
        batches_against_single_runs(b);
        a_batch_names_the_member();
        dense_sets_on_every_backend(b);
        single_precision_takes_the_steps(b);
        polynomial_zonotopes(b);
    });
    // one system each, over long horizons
    refuses_on_lean();
    decayed_states_have_sets();
    undamped_systems_stay_tight();
    a_weight_bounds_the_errors();
    return test::finish("linear_sys reach_standard_sound");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
