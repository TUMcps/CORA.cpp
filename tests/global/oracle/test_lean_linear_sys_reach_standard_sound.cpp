// test_lean_linear_sys_reach_standard_sound - alg::Standard's sound steps against CORALean
//
// The steps of alg::Standard for one system and one zonotope, and sys.reach with alg::Standard,
// against CORALean's LinearSys.reachStandardSoundFloat at nearest, bit for bit on lean and up to
// rounding on the other backends: the output sets over every step and at its end. The fixtures;
// random systems of one to six states with and without a varying input, an output matrix and an
// accepted Lyapunov weight, of orders from 0 to 50; many steps whose generators leave in turn,
// equal metrics among them;
// degenerate systems (no dynamics, a nilpotent matrix, no generators, an input that does not vary,
// zero outputs, magnitudes near the ends of the doubles); step sizes that are zero, negative, tiny
// or too large for an enclosure; and those that need substeps.

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// ORACLE: coracpp/linearSys/reach_standard_sound
// ORACLE: contDynamics/@linearSys/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "adaptive_sound_testing.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/json.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"
#include "oracle_testing.h"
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
using test::StandardCase;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The comparison ----------------------------------------------------------------------------------

/// What the compared runs contained.
struct Seen {
    int64_t runs = 0, none = 0, steps = 0, weighted = 0, reduced = 0, values = 0, public_steps = 0,
            substeps = 0;
};

/// The oracle's steps of the case.
std::optional<std::vector<lean::StandardSoundStep>> aux_theirs(const StandardCase &c) {
    const VerifyZonoSystem &S = c.system;
    std::optional<Tensor> B;
    if (S.k > 0) {
        B = Tensor::from_data(S.B, {S.n, S.k});
    }
    std::optional<lean::VerifyWeight> weight;
    if (!c.weight.P.empty()) {
        weight = lean::VerifyWeight{Tensor::from_data(c.weight.P, {S.n, S.n}),
                                    Tensor::from_data(c.weight.L, {S.n, S.n}), c.weight.a,
                                    c.weight.growth};
    }
    return lean::LinearSys(S.A, B, Tensor::from_data(S.C, {S.q, S.n}))
        .reach_standard_sound(
            Tensor::from_data(S.x0, {S.n, 1}), Tensor::from_data(S.G0, {S.n, S.m}),
            Tensor::from_data(S.uc, {S.k, 1}), Tensor::from_data(S.GU, {S.k, S.p}),
            {c.time_step, c.steps, c.order, c.speed}, weight);
}

/// An output set against the oracle's.
void aux_check_set(const std::string &at, const VerifyZono &mine,
                   const lean::SoundOutputSet &theirs, Seen &seen) {
    const auto q = int64_t(mine.c.size());
    test::oracle::check(at + " c", Tensor::from_data(mine.c, {q, 1}), theirs.c);
    test::oracle::check(at + " r", Tensor::from_data(mine.r, {q, 1}), theirs.r);
    test::check(mine.G.size() == theirs.G.size(), at + ": the same number of generators");
    for (std::size_t g = 0; g < mine.G.size() && g < theirs.G.size(); ++g) {
        test::oracle::check(at + " G" + std::to_string(g), Tensor::from_data(mine.G[g], {q, 1}),
                            theirs.G[g]);
    }
    seen.values += q * int64_t(2 + mine.G.size());
}

/// The run of the case with one curvature against the oracle's, step by step.
void aux_check_run(const StandardCase &c, Seen &seen) {
    const auto mine = test::standard_outputs(c);
    const auto theirs = aux_theirs(c);
    ++seen.runs;
    seen.weighted += c.weight.P.empty() ? 0 : 1;
    seen.none += mine ? 0 : 1;
    test::check(mine.has_value() == theirs.has_value(), c.name + ": steps in both or neither");
    if (!mine || !theirs) {
        return;
    }
    test::check(mine->size() == theirs->size(), c.name + ": the same number of steps");
    for (std::size_t j = 0; j < mine->size() && j < theirs->size(); ++j) {
        const std::string at = c.name + " step " + std::to_string(j);
        aux_check_set(at + " over", (*mine)[j].interval, (*theirs)[j].time_interval, seen);
        aux_check_set(at + " end", (*mine)[j].point, (*theirs)[j].time_point, seen);
        ++seen.steps;
        // fewer generators grow than the input adds: some left for the box
        const auto p = std::size_t(c.system.p);
        seen.reduced +=
            j > 0 && p > 0 && (*mine)[j].point.G.size() < (*mine)[j - 1].point.G.size() + p ? 1 : 0;
    }
}

/// The run of the case with both curvatures.
void aux_check_case(StandardCase c, Seen &seen) {
    c.speed = false;
    aux_check_run(c, seen);
    c.speed = true;
    c.name += " (speed)";
    aux_check_run(c, seen);
}


// The systems -------------------------------------------------------------------------------------

/// The case of the matrices: x0, G0 and A, all states as outputs, no input.
StandardCase aux_case(const std::string &name, const Tensor &A, const Tensor &x0, const Tensor &G0,
                      double time_step, int64_t steps, int order) {
    StandardCase c;
    c.name = name;
    c.system.A = A;
    c.system.n = c.system.q = A.shape()[0];
    c.system.x0 = x0.data();
    c.system.m = G0.shape()[1];
    c.system.G0 = G0.data();
    c.system.C = Tensor::eye(c.system.n).data();
    c.time_step = time_step;
    c.steps = steps;
    c.order = order;
    return c;
}

/// Adds the input B (uc + GU beta).
void aux_input(StandardCase &c, const Tensor &B, const Tensor &uc, const Tensor &GU) {
    c.system.k = B.shape()[1];
    c.system.B = B.data();
    c.system.uc = uc.data();
    c.system.p = GU.shape()[1];
    c.system.GU = GU.data();
}

/// Adds the outputs C x.
void aux_output(StandardCase &c, const Tensor &C) {
    c.system.q = C.shape()[0];
    c.system.C = C.data();
}

/// Adds a Lyapunov weight of A - growth I, which must be accepted.
void aux_weigh(StandardCase &c, double growth = 0) {
    const SparseMatrix A = SparseMatrix::from_dense(c.system.A);
    c.weight = priv_lyapunov_solve(A, LyapunovMethod::schur, growth);
    test::check(!c.weight.P.empty() &&
                    priv_lyapunov_certificate(A, c.weight.P, c.weight.L, c.weight.a, growth).ok,
                c.name + ": the weight is accepted");
}

/// A damped rotation of two states from a box about (1, 0).
StandardCase aux_rotation(const std::string &name) {
    return aux_case(name, Tensor({{-0.5, 2.0}, {-2.0, -0.5}}), Tensor({{1.0}, {0.0}}),
                    Tensor::eye(2) * 0.1, 0.1, 8, 3);
}


// The cases ---------------------------------------------------------------------------------------

/// The fixtures' requests, asked again.
void the_fixtures(Seen &seen) {
    for (const Json &j : test::wire_fixtures("reach_standard_sound.jsonl")) {
        const Json &req = j["request"];
        aux_check_case({"fixture " + req["id"].text, test::wire_system(req), test::wire_weight(req),
                        test::wire_value(req["timeStep"].text), req["steps"].integer(),
                        int(req["zonotopeOrder"].integer())},
                       seen);
    }
}

/// Random systems: every combination of an input, an output matrix and a weight, orders 0 to 50.
void random_systems(test::oracle::Random &rnd, Seen &seen) {
    const int orders[] = {0, 1, 2, 3, 5, 50};
    for (int i = 0; i < 24; ++i) {
        const int64_t n = 1 + i % 6;
        // a matrix shifted to be stable where it has a weight
        const Tensor shift = Tensor::eye(n) * ((i & 4) != 0 ? 1.0 + double(n) : 0.2);
        StandardCase c = aux_case("random " + std::to_string(i), rnd.matrix(n, n) - shift,
                                  rnd.matrix(n, 1), rnd.matrix(n, 1 + i % 3) * 0.1,
                                  rnd.uniform(0.01, 0.2), 10, orders[(i / 2) % 6]);
        if ((i & 1) != 0) {
            aux_input(c, rnd.matrix(n, 2), rnd.matrix(2, 1), rnd.matrix(2, 1 + i % 4) * 0.1);
        }
        if ((i & 2) != 0) {
            aux_output(c, rnd.matrix(1 + i % 3, n));
        }
        if ((i & 4) != 0) {
            aux_weigh(c);
        }
        aux_check_case(c, seen);
    }
}

/// Many steps at small orders: the generators leave for the box in turn, among them ones of equal
/// metric.
void reductions(Seen &seen) {
    for (const int order : {1, 2, 4}) {
        StandardCase c = aux_rotation("long, order " + std::to_string(order));
        aux_input(c, Tensor({{1.0, 0.0}, {0.5, 1.0}}), Tensor({{0.2}, {0.1}}),
                  Tensor({{0.05, 0.02, 0.0}, {0.0, 0.02, 0.05}}));
        c.steps = 40;
        c.order = order;
        aux_check_case(c, seen);
        // the generators of an input that no dynamics turn all have one metric
        c.name = "ties, order " + std::to_string(order);
        c.system.A = Tensor({{0.0, 0.0}, {0.0, 0.0}});
        c.steps = 12;
        aux_check_case(c, seen);
    }
}

/// Systems at the edges of what is defined.
void degenerate_systems(Seen &seen) {
    const Tensor x0({{1.0}, {-1.0}}), G0 = Tensor::eye(2) * 0.1;
    aux_check_case(aux_case("nilpotent", Tensor({{0.0, 1.0}, {0.0, 0.0}}), x0, G0, 0.1, 6, 2),
                   seen);
    // inputs: one that does not vary, one that B maps to zero, one of an integrator
    StandardCase c = aux_rotation("constant input");
    aux_input(c, Tensor({{1.0}, {0.5}}), Tensor({{0.3}}), Tensor({{0.0}}));
    aux_check_case(c, seen);
    c.name = "input of no effect";
    aux_input(c, Tensor({{0.0}, {0.0}}), Tensor({{0.3}}), Tensor({{0.2}}));
    aux_check_case(c, seen);
    c = aux_case("integrator", Tensor({{0.0, 1.0}, {0.0, 0.0}}), x0, G0, 0.1, 6, 2);
    aux_input(c, Tensor({{0.0}, {1.0}}), Tensor({{0.0}}), Tensor({{0.1}}));
    aux_check_case(c, seen);
    c.name = "integrator, weighted";
    c.steps = 60;
    aux_weigh(c, 0.125);
    aux_check_case(c, seen);
    c = aux_case("undamped", Tensor({{0.0, 1.0}, {-100.0, 0.0}}), x0, G0, 0.05, 60, 4);
    aux_weigh(c, 0.5);
    aux_check_case(c, seen);
    // sets and outputs that are points, no steps
    c = aux_rotation("a point");
    c.system.x0 = {0.0, 0.0};
    c.system.G0.assign(4, 0.0);
    aux_check_case(c, seen);
    c = aux_rotation("zero output");
    aux_output(c, Tensor({{0.0, 0.0}, {1.0, 0.0}}));
    aux_check_case(c, seen);
    c = aux_rotation("zero steps");
    c.steps = 0;
    aux_check_case(c, seen);
}

/// Step sizes with and without an enclosure, and magnitudes near the ends of the doubles.
void step_sizes(Seen &seen) {
    auto with = [&](const std::string &name, auto change) {
        StandardCase c = aux_rotation(name);
        aux_input(c, Tensor({{1.0}, {0.5}}), Tensor({{0.1}}), Tensor({{0.05}}));
        change(c);
        aux_check_case(c, seen);
    };
    with("zero step", [](StandardCase &c) { c.time_step = 0.0; });
    with("negative step", [](StandardCase &c) { c.time_step = -0.1; });
    with("tiny step", [](StandardCase &c) { c.time_step = 1e-300; });
    with("coarse step", [](StandardCase &c) { c.time_step = 1.5; });
    with("very coarse step", [](StandardCase &c) { c.time_step = 12.0; });
    with("too large a step", [](StandardCase &c) { c.time_step = 1e300; });
    with("tiny data", [](StandardCase &c) {
        c.system.x0 = {1e-290, 0.0};
        c.system.G0.assign(4, 1e-291);
    });
    with("subnormal data", [](StandardCase &c) {
        c.system.x0 = {1e-306, -3e-310};
        c.system.G0.assign(4, 1e-308);
    });
}

/// Steps whose series are refused, so that substeps enclose them: every combination of an input, a
/// constant one and an output matrix, of 6 to 8 halvings, damped so that the numbers stay finite.
void substeps(test::oracle::Random &rnd, Seen &seen) {
    for (int i = 0; i < 17; ++i) {
        const int64_t n = 1 + i % 3;
        const double size = 40.0 * std::pow(2.0, i / 8);
        StandardCase c = aux_case("substeps " + std::to_string(i),
                                  rnd.matrix(n, n) * (0.2 * size) - Tensor::eye(n) * size,
                                  rnd.matrix(n, 1), rnd.matrix(n, 2) * 0.1, 1.0, 3, 1 + i % 3);
        if ((i & 3) != 0) {
            const Tensor GU = rnd.matrix(2, 1 + i % 3) * ((i & 3) == 1 ? 0.0 : 0.1);
            aux_input(c, rnd.matrix(n, 2), rnd.matrix(2, 1) * ((i & 3) == 2 ? 0.0 : 1.0), GU);
        }
        if ((i & 4) != 0) {
            aux_output(c, rnd.matrix(2, n));
        }
        const int64_t before = seen.steps;
        aux_check_case(c, seen);
        seen.substeps += seen.steps - before;
    }
}


// The public call ---------------------------------------------------------------------------------

/// The state-space set of a zonotope of sys.reach: its last n generators are the box.
VerifyZono aux_state_set(const sets::Zonotope &Z) {
    const std::vector<double> c = Z.center().data(), G = Z.generators().data();
    const std::size_t n = c.size(), g = G.size() / n - n;
    VerifyZono H;
    H.c = c;
    H.r.resize(n);
    for (std::size_t j = 0; j < g; ++j) {
        H.G.emplace_back(G.begin() + std::ptrdiff_t(j * n),
                         G.begin() + std::ptrdiff_t((j + 1) * n));
    }
    for (std::size_t i = 0; i < n; ++i) {
        H.r[i] = G[(g + i) * n + i];
    }
    return H;
}

/// sys.reach with Standard against the oracle's steps: all states are outputs, no weight.
void aux_check_public(StandardCase c, bool speed, Seen &seen) {
    const VerifyZonoSystem &S = c.system;
    std::optional<Tensor> B;
    ReachProblem<> p;
    p.initial_set = sets::Zonotope(Tensor::from_data(S.x0, {S.n}),
                                   Tensor::from_data(S.G0, {S.n, S.m}).matrix_transpose());
    if (S.k > 0) {
        B = Tensor::from_data(S.B, {S.n, S.k});
        p.input_set = sets::Zonotope(Tensor::from_data(S.uc, {S.k}),
                                     Tensor::from_data(S.GU, {S.k, S.p}).matrix_transpose());
    }
    p.t_final = c.time_step * double(c.steps);
    const LinearSys sys = B ? LinearSys(S.A, *B) : LinearSys(S.A);
    alg::Standard standard{.time_step = c.time_step,
                           .curvature = speed ? alg::Curvature::speed : alg::Curvature::matrix};
    // 50 is the default order, which the run of such a case leaves
    if (c.order != 50) {
        standard.zonotope_order = c.order;
    }
    const ReachSet<> R = sys.reach(p, standard);
    // the step size and the curvature that the run used
    c.time_step = R.time_step;
    c.speed = speed;
    const auto theirs = aux_theirs(c);
    test::check(theirs.has_value() && theirs->size() == R.time_interval.size() &&
                    R.time_point.size() == R.time_interval.size() + 1,
                c.name + ": the public call has the oracle's steps");
    if (!theirs) {
        return;
    }
    const VerifyZonotopeStepper stepper(S);
    for (std::size_t k = 0; k < theirs->size() && k < R.time_interval.size(); ++k) {
        const std::string at = c.name + " public step " + std::to_string(k);
        aux_check_set(at + " over", stepper.output(aux_state_set(R.time_interval[k])),
                      (*theirs)[k].time_interval, seen);
        aux_check_set(at + " end", stepper.output(aux_state_set(R.time_point[k + 1])),
                      (*theirs)[k].time_point, seen);
        ++seen.public_steps;
    }
}

/// Random systems through sys.reach, with and without a varying input, orders 1 to 50.
void public_call(test::oracle::Random &rnd, Seen &seen) {
    const int orders[] = {1, 2, 5, 50};
    for (int i = 0; i < 16; ++i) {
        const int64_t n = 1 + i % 4;
        StandardCase c =
            aux_case("public " + std::to_string(i), rnd.matrix(n, n) - Tensor::eye(n) * 0.5,
                     rnd.matrix(n, 1), rnd.matrix(n, 1 + i % 3) * 0.1, 0.0625, 6, orders[i % 4]);
        if ((i & 2) != 0) {
            aux_input(c, rnd.matrix(n, 2), rnd.matrix(2, 1), rnd.matrix(2, 1 + i % 3) * 0.1);
        }
        aux_check_public(c, (i & 1) != 0, seen);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run(
        "linearSys.reachStandardSound",
        [](test::oracle::Random &rnd) {
            Seen seen;
            the_fixtures(seen);
            random_systems(rnd, seen);
            reductions(seen);
            degenerate_systems(seen);
            step_sizes(seen);
            substeps(rnd, seen);
            public_call(rnd, seen);
            // the runs contain what the header says
            test::check(seen.none > 0 && seen.weighted > 0 && seen.reduced > 0 &&
                            seen.public_steps > 0 && seen.substeps > 100,
                        "refused runs, weights, reduced states, public calls, substeps");
            std::cout << test::oracle::pass() << ": " << seen.runs << " runs (" << seen.none
                      << " without steps, " << seen.weighted << " weighted), " << seen.steps
                      << " steps (" << seen.reduced << " after a reduction, " << seen.public_steps
                      << " of sys.reach), " << seen.values << " values\n";
        },
        test::oracle::Tolerance{
            1e-11, "sums in another order: at most some 1e3 terms and steps, each off by "
                   "2.2e-16 of numbers up to 1e2"});
    return test::finish("lean linearSys reach_standard_sound");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
