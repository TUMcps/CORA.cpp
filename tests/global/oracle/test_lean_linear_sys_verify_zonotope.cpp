// test_lean_linear_sys_verify_zonotope - verify's sound zonotope algorithm against CORALean
//
// The sets of the zonotope algorithm's adaptive reach (priv_reach_adaptive_sound) are those of
// CORALean's LinearSys.verifyZonotopePassFloat on the grid of its steps (Lean's theorem
// verifyZonotopePassFloat_eq_reachAdaptiveSoundFloat): e^{A dt} as a ball, the carried zonotope,
// e^{A t} with scaled errors, the input's orders reduced by CORA's budget, a full step's output set
// checked by Farkas certificates; a violation is a witness trajectory. Here against the oracle,
// bit for bit at nearest: the passes on fixed grids (every step's output set and flags; steps
// propagated only; budgets that keep and that box the input's generators; a step too long for
// the input's series), the witnesses of violations and of none, and verify on systems of two to
// six states (verified, falsified, a safe and an unsafe set, inputs, an output matrix): the
// verdict of LinearSys.verifyZonotopeRunFloat on the grids and witnesses CORA.cpp used, and the
// steps of each of its passes, the rows that verify's sound check uses and the cells that stay
// open after each pass.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       19-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/verify.m
// ORACLE: contDynamics/@linearSys/private/priv_verifyRA_zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_reach_adaptive_sound.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"
#include "linear_sys_verify_zonotope_testing.h"
#include "oracle_testing.h"
#include "spec_testing.h"
#include "testing.h"

#include <algorithm>
#include <array>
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
using namespace cora::dynamics;
using namespace cora::specification;
using namespace test::zonotope_verify;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The pass on the grid, the curvatures by turns: a pass takes seconds in the oracle.
void aux_pass(const std::string &name, const Problem &P, const std::vector<VerifyGridStep> &grid,
              const LyapunovWeight &weight = {}) {
    static bool speed = false;
    speed = !speed;
    aux_pass_with(name + (speed ? " (speed)" : ""), P, grid, weight, speed);
}

/// A witness, CORA.cpp's check against the oracle's (a run without passes falsifies iff it holds).
void aux_witness(const std::string &name, const Problem &P, std::size_t spec, double t,
                 const std::vector<double> &b, const std::vector<double> &beta, double t_final) {
    VerifyZonotopePass pass(aux_system(P));
    const bool mine = pass.witness(P.specs[spec], t, b, beta);
    const Lean L = aux_lean(P);
    const lean::VerifyZonotopeWitness w{int64_t(spec), t,
                                        Tensor::from_data(b, {int64_t(b.size()), 1}),
                                        Tensor::from_data(beta, {int64_t(beta.size()), 1})};
    const std::optional<bool> theirs =
        L.sys.verify_zonotope_run(L.x0, L.G0, L.uc, L.GU, L.specs, {}, {w}, t_final);
    test::oracle::check(name + " witness", mine, theirs.has_value() && !*theirs);
}

/// The specification of the rows, as verify takes it.
Specification aux_spec(const VerifySpecSet &S) {
    std::vector<std::pair<Tensor, double>> rows;
    rows.reserve(S.b.size());
    for (std::size_t r = 0; r < S.b.size(); ++r) {
        rows.emplace_back(Tensor::from_data(S.a[r], {int64_t(S.a[r].size()), 1}), S.b[r]);
    }
    const Polytope H = test::polytope(rows);
    return S.safe ? Specification::safe_set(H) : Specification::unsafe_set(H);
}

/// Sorted, disjoint stretches [first, end) of the 2^30 cells into which verify cuts the horizon.
using Cells = std::vector<std::array<int64_t, 2>>;

/// The cells without those of [from, to).
Cells aux_without(const Cells &open, int64_t from, int64_t to) {
    Cells rest;
    for (const auto &[first, end] : open) {
        if (first < std::min(end, from)) {
            rest.push_back({first, std::min(end, from)});
        }
        if (std::max(first, to) < end) {
            rest.push_back({std::max(first, to), end});
        }
    }
    return rest;
}

/// The rows of the sound check are the specifications' own.
void aux_same_specs(const std::string &name, const std::vector<VerifySpecSet> &mine,
                    const std::vector<VerifySpecSet> &given) {
    test::check(mine.size() == given.size(), name + ": every specification is checked");
    for (std::size_t s = 0; s < mine.size() && s < given.size(); ++s) {
        test::check(mine[s].safe == given[s].safe && mine[s].a == given[s].a &&
                        mine[s].b == given[s].b,
                    name + " specification " + std::to_string(s) + ": checked as it is given");
    }
}

/// The cells still open after a pass, rebuilt from the oracle's flags: a flagged step removes its
/// own cells and no others.
void aux_remove_flagged(std::vector<Cells> &open, const std::vector<VerifyGridStep> &grid,
                        const Flags &flags, double t_final) {
    int64_t start = 0;
    test::check(flags.size() == grid.size(), "flags for every step of the grid");
    for (std::size_t j = 0; j < grid.size() && j < flags.size(); ++j) {
        const auto width = int64_t(std::llround(std::ldexp(grid[j].dt / t_final, 30)));
        for (std::size_t s = 0; s < open.size() && s < flags[j].size(); ++s) {
            if (flags[j][s]) {
                open[s] = aux_without(open[s], start, start + width);
            }
        }
        start += width;
    }
}

/// verify by the zonotope algorithm on eigen, which its first error bound takes for expm.
VerifyResult aux_public(const Problem &P, double t_final, VerifyZonotopeTrace &trace) {
    const BackendScope eigen("eigen");
    auto copy = [](const Tensor &x) { return Tensor::from_data(x.data(), x.shape()); };
    const LinearSys sys(copy(P.A), copy(P.B), copy(P.C));
    const Zonotope R0(copy(P.R0.center()), copy(P.R0.generators()));
    const Zonotope U(copy(P.U.center()), copy(P.U.generators()));
    std::vector<Specification> specs;
    specs.reserve(P.specs.size());
    for (const VerifySpecSet &S : P.specs) {
        specs.push_back(aux_spec(S));
    }
    return priv_verify_ra_zonotope(sys, R0, U, t_final, specs, &trace);
}

/// verify by the zonotope algorithm, its verdict against the oracle's run on the grids and the
/// witnesses it used, and each of its passes step by step.
void aux_verify(const std::string &name, const Problem &P, double t_final) {
    VerifyZonotopeTrace trace;
    // the run on eigen, its passes below on lean
    const VerifyResult mine = aux_public(P, t_final, trace);
    // the oracle's run on the same grids and witnesses
    const Lean L = aux_lean(P);
    std::vector<std::vector<lean::VerifyZonotopeGridStep>> passes;
    passes.reserve(trace.passes.size());
    for (const std::vector<VerifyGridStep> &grid : trace.passes) {
        passes.push_back(aux_lean_grid(grid));
    }
    std::vector<lean::VerifyZonotopeWitness> witnesses;
    witnesses.reserve(trace.witnesses.size());
    for (const VerifyZonoWitness &w : trace.witnesses) {
        witnesses.push_back({int64_t(w.spec), w.t, Tensor::from_data(w.b, {int64_t(w.b.size()), 1}),
                             Tensor::from_data(w.beta, {int64_t(w.beta.size()), 1})});
    }
    const std::optional<bool> theirs =
        L.sys.verify_zonotope_run(L.x0, L.G0, L.uc, L.GU, L.specs, passes, witnesses, t_final,
                                  aux_weight(trace.weight, P.A.shape()[0]), trace.speed);
    test::oracle::check(name + " verified", mine.verified, theirs.value_or(false));
    test::oracle::check(name + " falsified", mine.falsification.has_value(),
                        theirs.has_value() && !*theirs);
    // the rows of the specifications, and the cells the passes leave open
    aux_same_specs(name, trace.specs, P.specs);
    test::check(trace.open.size() == trace.passes.size(), name + ": open cells after every pass");
    std::vector<Cells> open(P.specs.size(), Cells{{0, int64_t(1) << 30}});
    for (std::size_t i = 0; i < trace.passes.size(); ++i) {
        const std::string at = name + " pass " + std::to_string(i);
        const Flags flags = aux_pass_with(at, P, trace.passes[i], trace.weight, trace.speed);
        aux_remove_flagged(open, trace.passes[i], flags, t_final);
        test::check(i < trace.open.size() && trace.open[i] == open,
                    at + ": the cells that stay open");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    // a box at rest whose side alone reaches the unsafe box: a check of the center passes it over
    test::oracle::run("linearSys.verifyZonotopeRun", [](test::oracle::Random &) {
        const VerifySpecSet beyond = aux_unsafe_box({0.4, -1.0}, {2.0, 1.0});
        const Problem rest{Tensor::zeros({2, 2}),
                           Tensor::zeros({2, 1}),
                           Tensor::eye(2),
                           aux_box({0.0, 0.0}, 0.5),
                           Zonotope(Tensor({0.0}), Tensor::zeros({1, 1})),
                           {beyond}};
        VerifyZonotopeTrace trace;
        test::check(aux_public(rest, 1.0, trace).falsification.has_value(),
                    "a box that only its side reaches: falsified");
    });
    if (test::failures > 0) {
        return test::finish("lean linearSys verifyZonotope");
    }
    // first: the verdicts alone; a verify that loses them fails here before a later case stalls
    test::oracle::run("linearSys.verifyZonotopeRun", [](test::oracle::Random &) {
        VerifySpecSet half;
        half.a = {{1.0, 0.0}};
        half.b = {1.2};
        VerifyZonotopeTrace trace;
        const Problem missed = aux_rotation({aux_unsafe_box({1.5, 1.5}, {2.0, 2.0}), half});
        test::check(aux_public(missed, 1.0, trace).verified, "returns: verified");
        // a thin unsafe box that only the generators of the sets reach
        const Problem thin = aux_rotation({aux_unsafe_box({1.05, -0.2}, {3.0, 0.2})});
        test::check(aux_public(thin, 1.0, trace).falsification.has_value(), "thin: falsified");
    });
    test::oracle::run("linearSys.verifyZonotopePass", [](test::oracle::Random &rnd) {
        // the rotation against an unsafe box it misses, a safe halfspace, and one it enters
        const VerifySpecSet missed = aux_unsafe_box({1.5, 1.5}, {2.0, 2.0});
        VerifySpecSet half;
        half.a = {{1.0, 0.0}};
        half.b = {1.2};
        const VerifySpecSet entered = aux_unsafe_box({0.0, -0.85}, {0.35, -0.6});
        const Problem P = aux_rotation({missed, half, entered});
        std::vector<VerifyGridStep> grid(20, {0.05, true, 0.0});
        aux_pass("uniform", P, grid);
        // propagated steps, a large budget that boxes the input's generators, varying sizes
        for (std::size_t j = 0; j < grid.size(); ++j) {
            grid[j].full = j % 3 != 1;
            grid[j].budget = j < 10 ? 1.0 : 0.0;
            grid[j].dt = 0.02 + 0.01 * double(j % 4);
        }
        aux_pass("mixed", P, grid);
        // a step too long for the input's series: no enclosure
        aux_pass("too long", P, {{0.05, true, 0.0}, {200.0, true, 0.0}});
        // six states, five inputs, two outputs, random stable dynamics
        const Tensor A6 = rnd.matrix(6, 6) - Tensor::eye(6) * 3.0;
        const Tensor B6 = rnd.matrix(6, 5);
        const Problem Q{
            A6,
            B6,
            rnd.matrix(2, 6),
            aux_box({1.0, 0.5, 0.0, -0.5, 0.2, 0.1}, 0.05),
            Zonotope(Tensor::from_data({0.1, 0.0, -0.1, 0.0, 0.05}, {5}), Tensor::eye(5) * 0.02),
            {aux_unsafe_box({2.0, 2.0}, {3.0, 3.0}), half}};
        std::vector<VerifyGridStep> g6(12, {0.04, true, 0.05});
        g6[3].full = false;
        aux_pass("six states", Q, g6);
        // a stable non-normal matrix: the scaled errors grow, the weight carries them smaller
        const Tensor T({{1.0, 2.0}, {-2.0, 0.5}});
        const Tensor J({{-0.2, 1.0}, {-1.0, -0.2}});
        const Tensor An = T.matmul(J).matmul(T.inv());
        Problem N = aux_rotation({missed, half});
        N.A = An;
        const LyapunovWeight wn =
            priv_lyapunov_solve(SparseMatrix::from_dense(An), LyapunovMethod::schur);
        const std::vector<VerifyGridStep> long_grid(56, {0.5, true, 0.0});
        test::check(priv_lyapunov_certificate(SparseMatrix::from_dense(An), wn.P, wn.L, wn.a).ok,
                    "weighted: the weight is accepted");
        aux_pass("weighted", N, long_grid, wn);
        aux_pass("unweighted", N, long_grid);
        // no decay: the weight of a double integrator allows a growth, over a long horizon
        N.A = Tensor({{0.0, 1.0}, {0.0, 0.0}});
        const SparseMatrix D = SparseMatrix::from_dense(N.A);
        const LyapunovWeight wd = priv_lyapunov_solve(D, LyapunovMethod::schur, 0.0625);
        test::check(priv_lyapunov_certificate(D, wd.P, wd.L, wd.a, wd.growth).ok,
                    "growth: the weight is accepted");
        aux_pass("weighted, with a growth", N, long_grid, wd);
    });
    test::oracle::run("linearSys.verifyZonotopeRun", [](test::oracle::Random &) {
        const VerifySpecSet entered = aux_unsafe_box({0.0, -0.85}, {0.35, -0.6});
        VerifySpecSet half;
        half.a = {{1.0, 0.0}};
        half.b = {0.9};
        const Problem P = aux_rotation({entered, half});
        // the center's trajectory crosses the box near t = 0.75, the start leaves the halfspace
        aux_witness("inside", P, 0, 0.75, {0.0, 0.0}, {0.0}, 3.0);
        aux_witness("outside", P, 0, 0.3, {1.0, 1.0}, {1.0}, 3.0);
        aux_witness("safe violated", P, 1, 0.01, {1.0, 1.0}, {1.0}, 3.0);
        aux_witness("safe kept", P, 1, 0.01, {-1.0, -1.0}, {-1.0}, 3.0);
        aux_witness("coefficient above 1", P, 1, 0.01, {1.5, 1.0}, {1.0}, 3.0);
    });
    test::oracle::run("linearSys.verifyZonotopeRun", [](test::oracle::Random &rnd) {
        // the rotation: an unsafe box it misses (verified), one it enters (falsified)
        const VerifySpecSet missed = aux_unsafe_box({1.5, 1.5}, {2.0, 2.0});
        const VerifySpecSet entered = aux_unsafe_box({0.0, -0.85}, {0.35, -0.6});
        VerifySpecSet half;
        half.a = {{1.0, 0.0}};
        half.b = {1.25};
        aux_verify("verified", aux_rotation({missed, half}), 3.0);
        // an unsafe box entered: many passes, the long tier's
        if (test::long_tier()) {
            aux_verify("falsified", aux_rotation({entered}), 3.0);
        }
        VerifySpecSet tight = half;
        tight.b = {1.05};
        aux_verify("safe falsified", aux_rotation({tight}), 3.0);
        // four states, two inputs, one output row
        const VerifySpecSet far = aux_unsafe_box({3.0, 3.0}, {4.0, 4.0});
        const Tensor A4 = rnd.matrix(4, 4) - Tensor::eye(4) * 2.5;
        const Tensor B4 = rnd.matrix(4, 2);
        const Problem Q{A4,
                        B4,
                        rnd.matrix(2, 4),
                        aux_box({1.0, 0.5, 0.0, -0.5}, 0.05),
                        Zonotope(Tensor::from_data({0.1, -0.1}, {2}), Tensor::eye(2) * 0.05),
                        {far}};
        aux_verify("four states", Q, 2.0);
        // x_2 passes 0.368 near t = 1.8 by inputs that vary, by a constant one only near t = 2:
        // the witness of the second step tried, in the oracle's check too (its passes are slow)
        VerifySpecSet low;
        low.a = {{0.0, 1.0}};
        low.b = {0.368089};
        const Problem late{Tensor({{-0.3, 2.0}, {-2.0, -0.3}}),
                           Tensor({{1.0, 0.0}, {0.5, 1.0}}),
                           Tensor::eye(2),
                           aux_box({1.0, 0.0}, 0.1),
                           Zonotope(Tensor::from_data({0.2, 0.1}, {2}), Tensor::eye(2) * 0.1),
                           {low}};
        VerifyZonotopeTrace seen;
        const VerifyResult r = aux_public(late, 2.0, seen);
        test::check(r.falsification.has_value() && !seen.witnesses.empty(), "late: falsified");
        if (r.falsification && !seen.witnesses.empty()) {
            const VerifyZonoWitness &w = seen.witnesses.back();
            aux_witness("late", late, w.spec, w.t, w.b, w.beta, 2.0);
        }
    });
    return test::finish("lean linearSys verify zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
