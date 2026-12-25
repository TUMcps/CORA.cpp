// test_lean_linear_sys_verify_zonotope_edges - the edges of verify's zonotope algorithm
//
// Flags and witnesses that one unit in the last place decides (on both sides of the edge of an
// offset, at the support and at the ends of the witness's boxes that the oracle computes), one
// stepper reused over grids, and a state that blows up, is stiff or is driven hard as the first or
// the second one. Against CORALean, bit for bit at nearest; the passes, witnesses and runs on fixed
// problems are test_lean_linear_sys_verify_zonotope.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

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
    return test::finish("lean linearSys verify zonotope edges");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
