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

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A problem: x' = A x + B u, y = C x, R0, U, and the specifications as rows.
struct Problem {
    Tensor A, B, C;
    Zonotope R0, U;
    std::vector<VerifySpecSet> specs;
};

/// The host system of the sound pass.
VerifyZonoSystem aux_system(const Problem &P) {
    VerifyZonoSystem S;
    S.A = P.A;
    S.n = P.A.shape()[0];
    S.x0 = P.R0.center().data();
    S.m = P.R0.nr_generators();
    S.G0 = P.R0.generators().matrix_transpose().data();
    // the input and the outputs
    S.k = P.B.shape()[1];
    S.B = P.B.data();
    S.uc = P.U.center().data();
    S.p = P.U.nr_generators();
    S.GU = P.U.generators().matrix_transpose().data();
    S.q = P.C.shape()[0];
    S.C = P.C.data();
    return S;
}

/// The oracle's system and the operands of a request.
struct Lean {
    lean::LinearSys sys;
    Tensor x0, G0, uc, GU;
    std::vector<lean::VerifyZonotopeSpec> specs;
};
Lean aux_lean(const Problem &P) {
    const VerifyZonoSystem S = aux_system(P);
    Lean L{lean::LinearSys(P.A, P.B, P.C),      Tensor::from_data(S.x0, {S.n, 1}),
           Tensor::from_data(S.G0, {S.n, S.m}), Tensor::from_data(S.uc, {S.k, 1}),
           Tensor::from_data(S.GU, {S.k, S.p}), {}};
    // the specifications as row matrices
    for (const VerifySpecSet &spec : P.specs) {
        std::vector<double> a;
        for (const std::vector<double> &row : spec.a) {
            a.insert(a.end(), row.begin(), row.end());
        }
        const auto r = int64_t(spec.b.size());
        L.specs.push_back(
            {spec.safe, Tensor::from_data(a, {r, S.q}), Tensor::from_data(spec.b, {r, 1})});
    }
    return L;
}

std::vector<lean::VerifyZonotopeGridStep> aux_lean_grid(const std::vector<VerifyGridStep> &grid) {
    std::vector<lean::VerifyZonotopeGridStep> out;
    out.reserve(grid.size());
    for (const VerifyGridStep &g : grid) {
        out.push_back({g.dt, g.full, g.budget});
    }
    return out;
}

/// The pass on the grid, CORA.cpp's against the oracle's, step by step.
/// The oracle's form of a weight (none if P is empty).
std::optional<lean::VerifyWeight> aux_weight(const LyapunovWeight &w, int64_t n) {
    if (w.P.empty()) {
        return std::nullopt;
    }
    return lean::VerifyWeight{Tensor::from_data(w.P, {n, n}), Tensor::from_data(w.L, {n, n}), w.a,
                              w.growth};
}

/// The oracle's flags of a pass: one vector per step, empty where the step is only propagated.
using Flags = std::vector<std::vector<bool>>;

/// The pass on the grid with one curvature, CORA.cpp's against the oracle's, step by step (in the
/// weight if given); returns the oracle's flags.
Flags aux_pass_with(const std::string &name, const Problem &P,
                    const std::vector<VerifyGridStep> &grid, const LyapunovWeight &weight,
                    bool speed) {
    VerifyZonotopePass pass(aux_system(P), speed ? alg::Curvature::speed : alg::Curvature::matrix);
    if (!weight.P.empty()) {
        pass.set_weight(weight);
    }
    const auto mine = pass.run(P.specs, grid);
    // the oracle on the same grid
    const Lean L = aux_lean(P);
    const auto theirs =
        L.sys.verify_zonotope_pass(L.x0, L.G0, L.uc, L.GU, L.specs, aux_lean_grid(grid),
                                   aux_weight(weight, P.A.shape()[0]), speed);
    test::check(mine.has_value() == theirs.has_value(), name + ": computed by both or neither");
    if (!mine || !theirs) {
        return {};
    }
    test::check(mine->size() == theirs->size(), name + ": the same steps");
    // each full step: its output set, bit for bit, and its flags
    for (std::size_t j = 0; j < mine->size() && j < theirs->size(); ++j) {
        const std::string at = name + " step " + std::to_string(j);
        const auto &a = (*mine)[j];
        const auto &b = (*theirs)[j];
        test::check(a.has_value() == b.has_value(), at + ": full in both or neither");
        if (!a || !b) {
            continue;
        }
        // the output set bit for bit, then the flags
        const auto q = int64_t(a->Y.c.size());
        test::oracle::check(at + " c", Tensor::from_data(a->Y.c, {q, 1}), b->c);
        test::oracle::check(at + " r", Tensor::from_data(a->Y.r, {q, 1}), b->r);
        test::check(a->Y.G.size() == b->G.size(), at + ": the same generators");
        for (std::size_t g = 0; g < a->Y.G.size() && g < b->G.size(); ++g) {
            test::oracle::check(at + " G" + std::to_string(g), Tensor::from_data(a->Y.G[g], {q, 1}),
                                b->G[g]);
        }
        // its flag per specification
        test::check(a->flags.size() == b->flags.size(), at + ": a flag per specification");
        for (std::size_t s = 0; s < a->flags.size() && s < b->flags.size(); ++s) {
            test::oracle::check(at + " flag " + std::to_string(s), bool(a->flags[s]),
                                bool(b->flags[s]));
        }
    }
    Flags flags;
    flags.reserve(theirs->size());
    for (const auto &step : *theirs) {
        flags.emplace_back();
        if (step) {
            flags.back().assign(step->flags.begin(), step->flags.end());
        }
    }
    return flags;
}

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

/// A box about c of radius r in every coordinate.
Zonotope aux_box(const std::vector<double> &c, double r) {
    const auto n = int64_t(c.size());
    std::vector<double> G(std::size_t(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        G[std::size_t(i * n + i)] = r;
    }
    return {Tensor::from_data(c, {n}), Tensor::from_data(G, {n, n})};
}

/// The rows of the box [lo, hi] of the outputs (an unsafe set) or of one halfspace a'y <= b.
VerifySpecSet aux_unsafe_box(const std::vector<double> &lo, const std::vector<double> &hi) {
    VerifySpecSet S;
    S.safe = false;
    for (std::size_t i = 0; i < lo.size(); ++i) {
        std::vector<double> e(lo.size(), 0.0);
        e[i] = 1.0;
        S.a.push_back(e);
        S.b.push_back(hi[i]);
        e[i] = -1.0;
        S.a.push_back(e);
        S.b.push_back(-lo[i]);
    }
    return S;
}

/// A damped rotation of two states pushed by one input (RAND01's form), y = x.
Problem aux_rotation(const std::vector<VerifySpecSet> &specs) {
    return {Tensor({{-0.5, 2.0}, {-2.0, -0.5}}),
            Tensor({{1.0}, {0.5}}),
            Tensor({{1.0, 0.0}, {0.0, 1.0}}),
            aux_box({1.0, 0.0}, 0.1),
            Zonotope(Tensor::from_data({0.2}, {1}), Tensor::from_data({0.1}, {1, 1})),
            specs};
}


// Knife edges -------------------------------------------------------------------------------------

/// The neighbouring doubles (holds, fails) of a predicate that holds at `yes` and not at `no`.
template <class F>
std::pair<double, double> aux_edge(double yes, double no, const F &holds) {
    for (int i = 0; i < 2000; ++i) {
        const double mid = yes + 0.5 * (no - yes);
        if (mid == yes || mid == no) {
            break;
        }
        (holds(mid) ? yes : no) = mid;
    }
    return {yes, no};
}

/// The two specifications on either side of the edge of the offset of row `row`: `yes` holds on Y.
void aux_edges(std::vector<VerifySpecSet> &out, const VerifyZono &Y, VerifySpecSet S,
               std::size_t row, double yes, double no) {
    const auto holds = [&](double b) {
        S.b[row] = b;
        return priv_verify_spec_holds(Y, S);
    };
    if (!holds(yes) || holds(no)) {
        return;
    }
    const auto [in, outside] = aux_edge(yes, no, holds);
    for (const double b : {in, outside}) {
        S.b[row] = b;
        out.push_back(S);
    }
}

/// On the output sets of some steps: safe halfspaces at their support, and unsafe triangles whose
/// rows turn around the set, so that a row alone or a generator's normal (of either sign, any pair
/// of rows) separates it by one unit in the last place.
void aux_knife_edges(const std::string &name, const Problem &P,
                     const std::vector<VerifyGridStep> &grid) {
    // the curvature of the comparison below: the edges are those of its sets
    VerifyZonotopePass pass(aux_system(P), alg::Curvature::matrix);
    const auto run = pass.run({}, grid);
    test::check(run.has_value(), name + ": the pass is computed");
    std::vector<VerifySpecSet> specs;
    for (std::size_t j = 1; run && j < run->size(); j += 3) {
        const VerifyZono &Y = (*run)[j]->Y;
        for (const auto &a : {std::vector<double>{1, 0}, {0, 1}, {-1, 0}, {0.6, -0.8}}) {
            VerifySpecSet safe;
            safe.a = {a};
            safe.b = {0.0};
            aux_edges(specs, Y, safe, 0, 8.0, -8.0);
        }
        // a triangle beyond the set in eight directions, one offset moved to the edge
        for (int turn = 0; turn < 8; ++turn) {
            const double angle = 0.7853981633974483 * turn + 0.1;
            VerifySpecSet tri;
            tri.safe = false;
            for (const double off : {3.141592653589793, 1.0, -1.0}) {
                const std::vector<double> a{std::cos(angle + off), std::sin(angle + off)};
                double reach = a[0] * Y.c[0] + a[1] * Y.c[1];
                for (const auto &g : Y.G) {
                    reach += std::abs(a[0] * g[0] + a[1] * g[1]);
                }
                reach += std::abs(a[0]) * Y.r[0] + std::abs(a[1]) * Y.r[1];
                tri.a.push_back(a);
                tri.b.push_back(reach + 0.05);
            }
            // the first row faces away: its offset decides how far the triangle reaches back
            const double facing = tri.b[0];
            tri.b[0] = facing - 8.0;
            aux_edges(specs, Y, tri, 0, facing - 8.0, facing + 8.0);
        }
    }
    test::check(specs.size() > 20, name + ": edges are found: " + std::to_string(specs.size()));
    Problem Q = P;
    Q.specs = specs;
    const Flags flags = aux_pass_with(name, Q, grid, {}, false);
    // a pair of neighbouring offsets splits the flag of its step
    std::size_t split = 0;
    for (const std::vector<bool> &step : flags) {
        for (std::size_t k = 0; k + 1 < step.size(); k += 2) {
            split += step[k] != step[k + 1] ? 1 : 0;
        }
    }
    test::check(split >= specs.size() / 2, name + ": on the edges: " + std::to_string(split));
}

/// A witness on either side of the edge of an offset, against the oracle.
void aux_witness_edges(const std::string &name, const Problem &P, double t,
                       const std::vector<double> &b, const std::vector<double> &beta) {
    VerifyZonotopePass pass(aux_system(P));
    for (const auto &a : {std::vector<double>{1, 0}, {0, 1}, {-0.6, -0.8}}) {
        VerifySpecSet safe;
        safe.a = {a};
        safe.b = {0.0};
        // violated (a witness holds) far below the set, not far above it
        const auto holds = [&](double off) {
            safe.b = {off};
            return pass.witness(safe, t, b, beta);
        };
        const bool sides = holds(-8.0) && !holds(8.0);
        test::check(sides, name + ": the witness holds below and not above");
        if (!sides) {
            continue;
        }
        const auto [in, outside] = aux_edge(-8.0, 8.0, holds);
        for (const double off : {in, outside}) {
            safe.b = {off};
            Problem Q = P;
            Q.specs = {safe};
            aux_witness(name + (off == in ? " inside" : " outside"), Q, 0, t, b, beta, 3.0);
        }
    }
}


// The values behind a flag and a witness ---------------------------------------------------------

/// The pass's flag at the support that the oracle computes: a safe halfspace holds above it and not
/// at it.
void aux_support_edges(const std::string &name, const Problem &P,
                       const std::vector<VerifyGridStep> &grid) {
    VerifyZonotopePass pass(aux_system(P));
    const auto mine = pass.run(P.specs, grid);
    const Lean L = aux_lean(P);
    const auto theirs = L.sys.verify_zonotope_pass(L.x0, L.G0, L.uc, L.GU, L.specs,
                                                   aux_lean_grid(grid), {}, pass.speed(), true);
    // per full step and safe halfspace: the flag at the support and just above it
    test::check(mine && theirs && mine->size() == theirs->size(), name + ": the same steps");
    for (std::size_t j = 0; mine && theirs && j < mine->size() && j < theirs->size(); ++j) {
        if (!(*mine)[j] || !(*theirs)[j]) {
            continue;
        }
        const auto &support = (*theirs)[j]->support;
        for (std::size_t s = 0; s < P.specs.size() && s < support.size(); ++s) {
            for (std::size_t r = 0; P.specs[s].safe && r < support[s].size(); ++r) {
                VerifySpecSet at;
                at.a = {P.specs[s].a[r]};
                at.b = {support[s][r]};
                const std::string what = name + " step " + std::to_string(j);
                test::check(!priv_verify_spec_holds((*mine)[j]->Y, at), what + ": not at it");
                at.b = {std::nextafter(support[s][r], std::numeric_limits<double>::infinity())};
                test::check(priv_verify_spec_holds((*mine)[j]->Y, at), what + ": above it");
            }
        }
    }
}

/// CORA.cpp's witness at the ends of the oracle's box of the output: a halfspace x_i <= b is
/// violated below the lower end and not at it, and so for -x_i and the upper end.
void aux_box_edges(const std::string &name, const Problem &P, double t,
                   const std::vector<double> &b, const std::vector<double> &beta) {
    const Lean L = aux_lean(P);
    const lean::VerifyZonotopeWitness w{0, t, Tensor::from_data(b, {int64_t(b.size()), 1}),
                                        Tensor::from_data(beta, {int64_t(beta.size()), 1})};
    std::vector<std::optional<lean::VerifyWitnessBoxes>> boxes;
    L.sys.verify_zonotope_run(L.x0, L.G0, L.uc, L.GU, L.specs, {}, {w}, 2.0 * t, {}, false, &boxes);
    test::check(boxes.size() == 1 && boxes[0].has_value(), name + ": the boxes");
    if (boxes.size() != 1 || !boxes[0]) {
        return;
    }
    const lean::VerifyWitnessBoxes &box = *boxes[0];
    VerifyZonotopePass pass(aux_system(P));
    const std::size_t q = box.y_lo.size();
    for (std::size_t i = 0; i < q; ++i) {
        for (const double sign : {1.0, -1.0}) {
            VerifySpecSet safe;
            safe.a = {std::vector<double>(q, 0.0)};
            safe.a[0][i] = sign;
            // the least value of sign x_i over the box
            const double least = sign > 0 ? box.y_lo[i] : -box.y_hi[i];
            const std::string what = name + " output " + std::to_string(i);
            safe.b = {least};
            test::check(!pass.witness(safe, t, b, beta), what + ": not at the end");
            safe.b = {std::nextafter(least, -std::numeric_limits<double>::infinity())};
            test::check(pass.witness(safe, t, b, beta), what + ": below the end");
        }
    }
}

/// Supports and boxes of the rotation and a dense system with three states and two outputs; the
/// supports also of a chain whose far state the input reaches by a small term only.
void values_of_the_oracle() {
    VerifySpecSet safe;
    safe.a = {{1.0, 0.0}, {0.0, 1.0}, {-0.6, -0.8}, {1e-9, -1.0}};
    safe.b = {2.0, 2.0, 2.0, 2.0};
    const Problem turn = aux_rotation({safe});
    const Problem skew{Tensor({{-0.5, 4.0, 0.0}, {0.0, -1.0, 2.0}, {0.25, 0.0, -2.0}}),
                       Tensor({{0.0}, {0.0}, {1.0}}),
                       Tensor({{1.0, 0.0, 0.0}, {0.5, -1.0, 0.25}}),
                       aux_box({1.0, -0.5, 0.25}, 0.0625),
                       Zonotope(Tensor({0.3}), Tensor({{0.1}})),
                       {safe}};
    const Problem chain{Tensor({{0.0, 1.0}, {0.0, 0.0}}),
                        Tensor({{0.0}, {1e-6}}),
                        Tensor::eye(2),
                        aux_box({1.0, 0.0}, 1e-9),
                        Zonotope(Tensor({1.0}), Tensor({{0.5}})),
                        {safe}};
    // the flags at the supports, then the witnesses at the ends of their boxes
    test::oracle::run("linearSys.verifyZonotopePass", [&](test::oracle::Random &) {
        const std::vector<VerifyGridStep> grid(6, {0.05, true, 0.0});
        std::vector<VerifyGridStep> reduced(6, {0.125, true, 1.0});
        reduced[2].full = false;
        for (const Problem *P : {&turn, &skew, &chain}) {
            aux_support_edges("support", *P, grid);
            aux_support_edges("support, reduced", *P, reduced);
        }
    });
    test::oracle::run("linearSys.verifyZonotopeRun", [&](test::oracle::Random &) {
        Problem id = skew, quiet = skew;
        id.C = Tensor::eye(3);
        quiet.U = Zonotope(Tensor({0.0}), Tensor({{0.0}}));
        VerifySpecSet three;
        three.a = {{1.0, 0.0, 0.0}};
        three.b = {2.0};
        id.specs = {three};
        for (const double t : {0.001, 0.75, 3.0}) {
            aux_box_edges("turn", turn, t, {1.0, -1.0}, {1.0});
            aux_box_edges("skew", skew, t, {-1.0, 0.5, 1.0}, {-0.5});
        }
    });
}


// State kept between the passes -------------------------------------------------------------------

/// The pass of a stepper that ran other grids before, against the oracle, which keeps nothing.
void aux_same_as_oracle(const std::string &name, const Problem &P, VerifyZonotopePass &pass,
                        const std::vector<VerifyGridStep> &grid) {
    const auto mine = pass.run(P.specs, grid);
    const Lean L = aux_lean(P);
    const auto theirs = L.sys.verify_zonotope_pass(L.x0, L.G0, L.uc, L.GU, L.specs,
                                                   aux_lean_grid(grid), {}, pass.speed());
    test::check(mine.has_value() == theirs.has_value(), name + ": computed by both or neither");
    if (!mine || !theirs) {
        return;
    }
    test::check(mine->size() == theirs->size(), name + ": the same steps");
    for (std::size_t j = 0; j < mine->size() && j < theirs->size(); ++j) {
        const std::string at = name + " step " + std::to_string(j);
        const auto &a = (*mine)[j];
        const auto &b = (*theirs)[j];
        test::check(a.has_value() == b.has_value(), at + ": full in both or neither");
        if (!a || !b) {
            continue;
        }
        // the output set bit for bit, then the flags
        const auto q = int64_t(a->Y.c.size());
        test::oracle::check(at + " c", Tensor::from_data(a->Y.c, {q, 1}), b->c);
        test::oracle::check(at + " r", Tensor::from_data(a->Y.r, {q, 1}), b->r);
        test::check(a->Y.G.size() == b->G.size(), at + ": the same generators");
        for (std::size_t g = 0; g < a->Y.G.size() && g < b->G.size(); ++g) {
            test::oracle::check(at + " G" + std::to_string(g), Tensor::from_data(a->Y.G[g], {q, 1}),
                                b->G[g]);
        }
        test::check(std::vector<bool>(a->flags.begin(), a->flags.end()) ==
                        std::vector<bool>(b->flags.begin(), b->flags.end()),
                    at + ": the flags");
    }
}

/// One stepper over grids that share step sizes and differ in all else, as verify reuses it.
void aux_reused(const std::string &name, const Problem &P) {
    VerifyZonotopePass pass(aux_system(P));
    const std::vector<VerifyGridStep> first(8, {0.05, true, 0.0});
    std::vector<VerifyGridStep> second{{0.05, false, 0.0}, {0.05, false, 0.0}, {0.1, true, 1.0},
                                       {0.05, true, 1.0},  {0.1, false, 0.0},  {0.05, true, 0.0}};
    aux_same_as_oracle(name + " first", P, pass, first);
    aux_same_as_oracle(name + " other budgets and steps", P, pass, second);
    pass.witness(P.specs.front(), 0.3, std::vector<double>(2, 1.0), {1.0});
    aux_same_as_oracle(name + " after a witness", P, pass, first);
    // the adaptive reach as verify's refinements call it, on one stepper
    std::vector<CellStretch> verified;
    for (const double emax : {0.2, 0.02, 0.004}) {
        const auto steps = priv_reach_adaptive_sound(pass, {1.0, emax, 30, verified});
        test::check(steps.has_value(), name + ": the reach");
        if (!steps) {
            return;
        }
        std::vector<VerifyGridStep> grid;
        for (const AdaptiveSoundStep &step : *steps) {
            grid.push_back({step.dt, step.sets.has_value(), step.budget});
        }
        aux_same_as_oracle(name + " reach " + std::to_string(emax), P, pass, grid);
        verified = {{0, int64_t(1) << 28}};
    }
}


// The first coordinate ----------------------------------------------------------------------------

/// The second state first: the same problem in other coordinates.
Problem aux_swapped(const Problem &P) {
    const Tensor J({{0.0, 1.0}, {1.0, 0.0}});
    Problem Q = P;
    Q.A = J.matmul(P.A).matmul(J);
    Q.B = J.matmul(P.B);
    Q.C = P.C.matmul(J);
    Q.R0 =
        Zonotope(J.matmul(P.R0.center().expand_dims(-1)).squeeze(-1), P.R0.generators().matmul(J));
    return Q;
}

/// The verdict of the pass on one step where values may leave the range of doubles; the oracle's
/// reply cannot carry a NaN, so its run answers for its sets.
void aux_out_of_range(const std::string &name, const Problem &P, double t_final) {
    const std::vector<VerifyGridStep> grid{{t_final, true, 0.0}};
    VerifyZonotopePass pass(aux_system(P));
    const auto mine = pass.run(P.specs, grid);
    bool verified = mine.has_value();
    for (std::size_t j = 0; verified && j < mine->size(); ++j) {
        const std::vector<char> &flags = (*mine)[j]->flags;
        verified = std::all_of(flags.begin(), flags.end(), [](char f) { return f != 0; });
    }
    const Lean L = aux_lean(P);
    const std::optional<bool> theirs = L.sys.verify_zonotope_run(
        L.x0, L.G0, L.uc, L.GU, L.specs, {aux_lean_grid(grid)}, {}, t_final);
    test::oracle::check(name + " verified", verified, theirs.value_or(false));
}

/// One state alone is out of range or drives the steps, first or second: computed by neither, or
/// by both with the same sets; the reach takes the same grid in either order.
void aux_first_coordinate() {
    VerifySpecSet box = aux_unsafe_box({5.0, 5.0}, {6.0, 6.0});
    const Zonotope R0 = aux_box({1.0, 0.0}, 0.1);
    const Zonotope U(Tensor::from_data({0.0}, {1}), Tensor::zeros({1, 1}));
    const Problem blows{
        Tensor({{800.0, 0.0}, {0.0, -1.0}}), Tensor::zeros({2, 1}), Tensor::eye(2), R0, U, {box}};
    const Problem huge{Tensor::eye(2) * -1.0,
                       Tensor({{1e308}, {0.0}}),
                       Tensor::eye(2),
                       R0,
                       Zonotope(Tensor::from_data({10.0}, {1}), Tensor::zeros({1, 1})),
                       {box}};
    for (const auto &[name, P] : {std::pair{"blows up", blows}, std::pair{"huge input", huge}}) {
        aux_out_of_range(std::string(name) + " first", P, 1.0);
        aux_out_of_range(std::string(name) + " second", aux_swapped(P), 1.0);
    }
    // the first state alone needs small steps
    const Problem stiff{Tensor({{-30.0, 0.0}, {0.0, -0.1}}),
                        Tensor({{4.0}, {0.0}}),
                        Tensor::eye(2),
                        R0,
                        Zonotope(Tensor::from_data({1.0}, {1}), Tensor::from_data({0.5}, {1, 1})),
                        {box}};
    std::vector<std::vector<double>> sizes;
    for (const Problem &P : {stiff, aux_swapped(stiff)}) {
        VerifyZonotopePass pass(aux_system(P));
        const auto steps = priv_reach_adaptive_sound(pass, {2.0, 0.02, 30, {}});
        test::check(steps.has_value(), "stiff: the reach");
        sizes.emplace_back();
        std::vector<VerifyGridStep> grid;
        for (std::size_t j = 0; steps && j < steps->size(); ++j) {
            sizes.back().push_back((*steps)[j].dt);
            grid.push_back({(*steps)[j].dt, (*steps)[j].sets.has_value(), (*steps)[j].budget});
        }
        aux_same_as_oracle("stiff", P, pass, grid);
    }
    test::check(sizes[0] == sizes[1], "stiff: the same steps whichever state comes first");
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
        aux_verify("falsified", aux_rotation({entered}), 3.0);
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
    });
    test::oracle::run("linearSys.verifyZonotopePass", [](test::oracle::Random &) {
        VerifySpecSet half;
        half.a = {{1.0, 0.0}};
        half.b = {1.2};
        const Problem P = aux_rotation({half, aux_unsafe_box({1.05, -0.2}, {3.0, 0.2})});
        // flags and witnesses that one unit in the last place decides
        const std::vector<VerifyGridStep> grid(8, {0.08, true, 0.0});
        aux_knife_edges("edges", P, grid);
        std::vector<VerifyGridStep> reduced(8, {0.08, true, 1.0});
        aux_knife_edges("edges, boxed input", P, reduced);
        aux_witness_edges("witness", P, 0.75, {0.0, 0.0}, {0.0});
        aux_witness_edges("witness at a corner", P, 0.1, {1.0, -1.0}, {1.0});
        aux_reused("reused", P);
        aux_first_coordinate();
    });
    values_of_the_oracle();
    return test::finish("lean linearSys verify zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
