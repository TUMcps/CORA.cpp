// test_lean_linear_sys_reach_adaptive_sound - the adaptive sound reach against CORALean
//
// priv_reach_adaptive_sound, the steps of verify's zonotope algorithm, against CORALean's
// LinearSys.reachAdaptiveSoundFloat, bit for bit at nearest: the cells, step size, budget, errors
// and both output sets of every step, and whether there are steps at all. The fixtures; random
// systems of one to five states with and without a varying input, an output matrix, an accepted
// Lyapunov weight and skipped stretches; degenerate ones (no dynamics, a nilpotent matrix, no
// generators, an input that does not vary, zero outputs, a horizon or a bound that is zero or
// negative, one cell, all cells skipped, magnitudes near the ends of the doubles); and the largest
// number of trials that is one too few. The runs contain refused trials, halved and doubled steps.

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/private/priv_reach_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "adaptive_sound_testing.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_reach_adaptive_sound.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::AdaptiveCase;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The comparison ----------------------------------------------------------------------------------

/// What the compared runs contained.
struct Seen {
    int64_t runs = 0, none = 0, steps = 0, skipped = 0, halved = 0, doubled = 0, budgets = 0;
    int64_t weighted = 0, values = 0;
};

/// The oracle's steps of the case.
std::optional<std::vector<lean::AdaptiveSoundStep>> aux_theirs(const AdaptiveCase &c) {
    const VerifyZonoSystem &S = c.system;
    std::optional<Tensor> B;
    if (S.k > 0) {
        B = Tensor::from_data(S.B, {S.n, S.k});
    }
    const lean::LinearSys sys(S.A, B, Tensor::from_data(S.C, {S.q, S.n}));
    // the options and the weight
    lean::AdaptiveSoundRequest request{c.options.t_final,    c.options.error, c.options.levels, {},
                                       c.options.max_trials, c.speed};
    for (const CellStretch &s : c.options.skip) {
        request.skip.emplace_back(s[0], s[1]);
    }
    std::optional<lean::VerifyWeight> weight;
    if (!c.weight.P.empty()) {
        weight = lean::VerifyWeight{Tensor::from_data(c.weight.P, {S.n, S.n}),
                                    Tensor::from_data(c.weight.L, {S.n, S.n}), c.weight.a,
                                    c.weight.growth};
    }
    return sys.reach_adaptive_sound(
        Tensor::from_data(S.x0, {S.n, 1}), Tensor::from_data(S.G0, {S.n, S.m}),
        Tensor::from_data(S.uc, {S.k, 1}), Tensor::from_data(S.GU, {S.k, S.p}), request, weight);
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
void aux_check_run(const AdaptiveCase &c, Seen &seen) {
    VerifyZonotopePass stepper = test::adaptive_pass(c);
    const auto mine = priv_reach_adaptive_sound(stepper, c.options);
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
        const AdaptiveSoundStep &a = (*mine)[j];
        const lean::AdaptiveSoundStep &b = (*theirs)[j];
        // the cells, the tuning and the errors
        test::check(a.start == b.start && a.width == b.width, at + ": the same cells");
        test::oracle::check(at + " tuning", Tensor({{a.dt, a.budget, a.error, a.error_end}}),
                            lean::Tensor(Tensor({{b.time_step, b.budget, b.error, b.error_end}})));
        test::check(a.sets.has_value() == b.sets.has_value(), at + ": sets in both or neither");
        // the sets over the step and at its end
        if (a.sets && b.sets) {
            aux_check_set(at + " over", a.sets->first, b.sets->first, seen);
            aux_check_set(at + " end", a.sets->second, b.sets->second, seen);
        }
        ++seen.steps;
        seen.values += 4;
        seen.skipped += a.sets ? 0 : 1;
        seen.budgets += a.budget > 0 ? 1 : 0;
        seen.halved += j > 0 && a.width < (*mine)[j - 1].width ? 1 : 0;
        seen.doubled += j > 0 && a.width > (*mine)[j - 1].width ? 1 : 0;
    }
}

/// The run of the case with both curvatures.
void aux_check_case(AdaptiveCase c, Seen &seen) {
    c.speed = false;
    aux_check_run(c, seen);
    c.speed = true;
    c.name += " (speed)";
    aux_check_run(c, seen);
}


// The systems -------------------------------------------------------------------------------------

/// The case of the matrices: the center and generators of the sets, B (k inputs), C (all states
/// without one).
AdaptiveCase aux_case(const std::string &name, const Tensor &A, const Tensor &x0, const Tensor &G0,
                      const AdaptiveSoundOptions &options) {
    AdaptiveCase c;
    c.name = name;
    c.system.A = A;
    c.system.n = c.system.q = A.shape()[0];
    c.system.x0 = x0.data();
    c.system.m = G0.shape()[1];
    c.system.G0 = G0.data();
    c.system.C = Tensor::eye(c.system.n).data();
    c.options = options;
    return c;
}

/// Adds the input B (uc + GU beta).
void aux_input(AdaptiveCase &c, const Tensor &B, const Tensor &uc, const Tensor &GU) {
    c.system.k = B.shape()[1];
    c.system.B = B.data();
    c.system.uc = uc.data();
    c.system.p = GU.shape()[1];
    c.system.GU = GU.data();
}

/// Adds the outputs C x.
void aux_output(AdaptiveCase &c, const Tensor &C) {
    c.system.q = C.shape()[0];
    c.system.C = C.data();
}

/// Adds a Lyapunov weight of A - growth I, which must be accepted.
void aux_weigh(AdaptiveCase &c, double growth = 0) {
    const SparseMatrix A = SparseMatrix::from_dense(c.system.A);
    c.weight = priv_lyapunov_solve(A, LyapunovMethod::schur, growth);
    test::check(!c.weight.P.empty() &&
                    priv_lyapunov_certificate(A, c.weight.P, c.weight.L, c.weight.a, growth).ok,
                c.name + ": the weight is accepted");
}

/// A damped rotation of two states from a box about (1, 0).
AdaptiveCase aux_rotation(const std::string &name, const AdaptiveSoundOptions &options) {
    return aux_case(name, Tensor({{-0.5, 2.0}, {-2.0, -0.5}}), Tensor({{1.0}, {0.0}}),
                    Tensor::eye(2) * 0.1, options);
}


// The cases ---------------------------------------------------------------------------------------

/// Random systems: every combination of an input, an output matrix, a weight and skipped stretches.
void random_systems(test::oracle::Random &rnd, Seen &seen) {
    for (int i = 0; i < 16; ++i) {
        const int64_t n = 1 + i % 5;
        const int64_t cells = int64_t(1) << 20;
        AdaptiveSoundOptions options;
        options.t_final = rnd.uniform(0.3, 1.5);
        options.error = rnd.uniform(0.2, 0.8);
        options.levels = 20;
        options.max_trials = 2000;
        // stretches at any cell: a step that is partly in one has its sets
        if (i & 1) {
            const auto from = int64_t(rnd.uniform(0.0, 0.4) * double(cells));
            options.skip = {{from, from + cells / 3}, {cells - cells / 8, cells}};
        }
        // a matrix shifted to be stable
        const Tensor A = rnd.matrix(n, n) - Tensor::eye(n) * (1.0 + double(n));
        AdaptiveCase c = aux_case("random " + std::to_string(i), A, rnd.matrix(n, 1),
                                  rnd.matrix(n, 1 + i % 3) * 0.1, options);
        if (i & 2) {
            aux_input(c, rnd.matrix(n, 2), rnd.matrix(2, 1), rnd.matrix(2, 1 + i % 4) * 0.1);
        }
        if (i & 4) {
            aux_output(c, rnd.matrix(1 + i % 3, n));
        }
        if (i & 8) {
            aux_weigh(c);
        }
        aux_check_case(c, seen);
    }
}

/// Runs that need many halvings and doublings: a stiff mode that dies out, a solution that grows,
/// a non-normal matrix with a weight, and skipped stretches.
void level_changes(Seen &seen) {
    const AdaptiveSoundOptions options{2.0, 0.05, 24, {}, 5000};
    aux_check_case(aux_case("stiff", Tensor({{-40.0, 1.0}, {0.0, -0.5}}), Tensor({{1.0}, {1.0}}),
                            Tensor::eye(2) * 0.05, options),
                   seen);
    // a growing solution needs ever shorter steps
    AdaptiveCase g = aux_case("growing", Tensor({{1.2, 2.0}, {-2.0, 1.2}}), Tensor({{0.2}, {0.0}}),
                              Tensor::eye(2) * 0.02, {3.0, 0.3, 24, {}, 5000});
    aux_check_case(g, seen);
    aux_input(g, Tensor({{1.0}, {0.5}}), Tensor({{0.02}}), Tensor({{0.005}}));
    g.name = "growing, with an input";
    g.options.skip = {{0, int64_t(1) << 22}};
    aux_check_case(g, seen);
    // the scaled errors of a non-normal matrix, carried in the weight and not
    const Tensor T({{1.0, 2.0}, {-2.0, 0.5}});
    const Tensor A = T.matmul(Tensor({{-0.2, 1.0}, {-1.0, -0.2}})).matmul(T.inv());
    AdaptiveCase c = aux_case("non-normal", A, Tensor({{1.0}, {0.0}}), Tensor::eye(2) * 0.1,
                              {4.0, 0.3, 24, {}, 5000});
    aux_input(c, Tensor({{1.0}, {0.5}}), Tensor({{0.2}}), Tensor({{0.05}}));
    aux_check_case(c, seen);
    c.name = "non-normal, weighted";
    aux_weigh(c);
    aux_check_case(c, seen);
    // skipped cells take long steps, the ones between them short ones
    const int64_t cells = int64_t(1) << 24;
    c.name = "skipped stretches";
    c.options.skip = {{0, cells / 4}, {cells / 2, 3 * (cells / 4)}, {cells / 3, cells / 3}};
    aux_check_case(c, seen);
}

/// Systems and options at the edges of what is defined.
void degenerate_systems(Seen &seen) {
    const AdaptiveSoundOptions options{1.0, 0.2, 16, {}, 500};
    const Tensor x0({{1.0}, {-1.0}}), G0 = Tensor::eye(2) * 0.1;
    aux_check_case(aux_case("no dynamics", Tensor({{0.0, 0.0}, {0.0, 0.0}}), x0, G0, options),
                   seen);
    aux_check_case(aux_case("nilpotent", Tensor({{0.0, 1.0}, {0.0, 0.0}}), x0, G0, options), seen);
    // inputs: one that does not vary, one that B maps to zero, a singular A
    AdaptiveCase c = aux_rotation("constant input", options);
    aux_input(c, Tensor({{1.0}, {0.5}}), Tensor({{0.3}}), Tensor({{0.0}}));
    aux_check_case(c, seen);
    c.name = "input of no effect";
    aux_input(c, Tensor({{0.0}, {0.0}}), Tensor({{0.3}}), Tensor({{0.2}}));
    aux_check_case(c, seen);
    c = aux_case("integrator", Tensor({{0.0, 1.0}, {0.0, 0.0}}), x0, G0, options);
    aux_input(c, Tensor({{0.0}, {1.0}}), Tensor({{0.0}}), Tensor({{0.1}}));
    aux_check_case(c, seen);
    c.name = "integrator, weighted";
    aux_weigh(c, 1.0);
    aux_check_case(c, seen);
    // sets and outputs that are points
    c = aux_rotation("a point", options);
    c.system.x0 = {0.0, 0.0};
    c.system.G0.assign(4, 0.0);
    aux_check_case(c, seen);
    c = aux_rotation("zero output", options);
    aux_output(c, Tensor({{0.0, 0.0}, {1.0, 0.0}}));
    aux_check_case(c, seen);
}

/// Options for which there may be no steps, and magnitudes near the ends of the doubles.
void refused_runs(Seen &seen) {
    const AdaptiveSoundOptions options{1.0, 0.2, 16, {}, 500};
    auto with = [&](const std::string &name, auto change) {
        AdaptiveCase c = aux_rotation(name, options);
        aux_input(c, Tensor({{1.0}, {0.5}}), Tensor({{0.1}}), Tensor({{0.05}}));
        change(c);
        aux_check_case(c, seen);
    };
    with("zero horizon", [](AdaptiveCase &c) { c.options.t_final = 0.0; });
    with("negative horizon", [](AdaptiveCase &c) { c.options.t_final = -1.0; });
    with("zero bound", [](AdaptiveCase &c) { c.options.error = 0.0; });
    with("negative bound", [](AdaptiveCase &c) { c.options.error = -0.1; });
    with("bound below the rounding", [](AdaptiveCase &c) { c.options.error = 1e-17; });
    with("one cell", [](AdaptiveCase &c) { c.options.levels = 0; });
    with("one cell, wide bound", [](AdaptiveCase &c) {
        c.options.levels = 0;
        c.options.t_final = 0.125;
        c.options.error = 10.0;
    });
    with("too few levels", [](AdaptiveCase &c) { c.options.levels = 2; });
    with("all skipped", [](AdaptiveCase &c) { c.options.skip = {{0, int64_t(1) << 16}}; });
    with("no trials", [](AdaptiveCase &c) { c.options.max_trials = 0; });
    // halvings that leave the normal numbers, products that overflow
    with("tiny horizon", [](AdaptiveCase &c) { c.options.t_final = 1e-300; });
    with("tiny bound and data", [](AdaptiveCase &c) {
        c.options.error = 1e-305;
        std::fill(c.system.x0.begin(), c.system.x0.end(), 0.0);
        std::fill(c.system.G0.begin(), c.system.G0.end(), 1e-306);
    });
    with("overflow", [](AdaptiveCase &c) { c.system.x0 = {1e308, -1e308}; });
}

/// The least number of trials with which a run succeeds, and one trial less.
void trials_run_out(Seen &seen) {
    AdaptiveCase c = aux_rotation("enough trials", {1.0, 0.2, 16, {}, 500});
    auto succeeds = [&](int64_t trials) {
        AdaptiveSoundOptions options = c.options;
        options.max_trials = trials;
        VerifyZonotopePass stepper = test::adaptive_pass(c);
        return priv_reach_adaptive_sound(stepper, options).has_value();
    };
    int64_t least = 1;
    while (least < 500 && !succeeds(least)) {
        ++least;
    }
    // more trials than steps: some were refused
    c.options.max_trials = least;
    aux_check_case(c, seen);
    c.name = "one trial too few";
    --c.options.max_trials;
    aux_check_case(c, seen);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linearSys.reachAdaptiveSound", [](test::oracle::Random &rnd) {
        Seen seen;
        for (const AdaptiveCase &c : test::adaptive_fixtures()) {
            aux_check_case(c, seen);
        }
        random_systems(rnd, seen);
        level_changes(seen);
        degenerate_systems(seen);
        refused_runs(seen);
        trials_run_out(seen);
        // the runs contain what the header says
        test::check(seen.none > 0 && seen.skipped > 0 && seen.halved > 0 && seen.doubled > 0 &&
                        seen.budgets > 0 && seen.weighted > 0,
                    "refused runs, skipped, halved and doubled steps, budgets and weights");
        std::cout << test::oracle::pass() << ": " << seen.runs << " runs (" << seen.none
                  << " without steps, " << seen.weighted << " weighted), " << seen.steps
                  << " steps (" << seen.skipped << " skipped, " << seen.halved << " halved, "
                  << seen.doubled << " doubled), " << seen.values << " values\n";
    });
    return test::finish("lean linearSys reach_adaptive_sound");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
