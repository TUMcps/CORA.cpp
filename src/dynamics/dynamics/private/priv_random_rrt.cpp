// priv_random_rrt - the runs of alg::RandomRrt: a random tree that explores the reachable set
//
// The reachable set of the problem is computed with the step reach_step. The tree starts at N
// points of the initial set (extreme points with vert_samp). At each step k, each of the N runs
// draws a target in the time-point set R(t_k) enlarged by stretch_fac, takes the node closest to
// it (the distance scaled by the radii of the enlarged set's box, plus eps), runs one step from it
// with every vertex of the input set (no input without one) and keeps the end closest to the
// target; the run continues the history of that node. The runs are sampled at the steps.
//
// Syntax:
//           Trajectory T = priv_random_rrt(problem, alg, N, rng, simulate, reach);
//
// Inputs:
//           problem - the problem of reach: initial_set (a Zonotope or Interval), input_set
//             (optional), t_final
//           alg - alg::RandomRrt
//           N - the number of runs, at least 1
//           rng - the random generator
//           simulate - the runs of one step (SimulatePiece)
//           reach - the reachable set with a step (ReachWithStep)
//
// Outputs:
//           T - the N runs at the steps of the reachable set
//
// See also: priv_random_standard, priv_set_points

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/private/priv_simulateRRT.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/random_rrt.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/dynamics/private/priv_simulate_random.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace cora::dynamics::priv {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The tree ----------------------------------------------------------------------------------------

/// The tree: the nodes of the last step (N * n, row-major) and the history of every run.
struct Tree {
    std::vector<double> nodes;                ///< the ends of the runs at the last step
    std::vector<std::vector<double>> history; ///< the points of each run so far, row-major
    std::size_t n = 0;                        ///< the dimension of the states
};

/// The initial set as the zonotope that reach takes.
sets::Zonotope aux_zonotope(const sets::Set &S) {
    if (S.is<sets::Zonotope>()) {
        return S.as<sets::Zonotope>();
    }
    if (S.is<sets::Interval>()) {
        return sets::Zonotope(S.as<sets::Interval>());
    }
    CORA_FAIL(Error::not_supported, "the rrt sampling computes a reachable set, which needs a "
                                    "Zonotope or Interval as initial_set, not a " +
                                        S.class_name());
}


// Points ------------------------------------------------------------------------------------------

/// The row of P (rows, n) closest to x (n) in the distance scaled by 1 / scale.
std::size_t aux_nearest(const std::vector<double> &x, const std::vector<double> &P,
                        const std::vector<double> &scale) {
    const std::size_t n = x.size();
    std::size_t best = 0;
    double best_d = std::numeric_limits<double>::infinity();
    for (std::size_t r = 0; r < P.size() / n; ++r) {
        double d = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double e = (P[r * n + i] - x[i]) / scale[i];
            d += e * e;
        }
        if (d < best_d) {
            best_d = d;
            best = r;
        }
    }
    return best;
}

/// The row r of P (rows, n), as data.
std::vector<double> aux_row(const std::vector<double> &P, std::size_t r, std::size_t n) {
    return {P.begin() + std::ptrdiff_t(r * n), P.begin() + std::ptrdiff_t((r + 1) * n)};
}


// Steps -------------------------------------------------------------------------------------------

/// The roots of the tree: N points of the initial set, each its own history.
Tree aux_roots(const sets::Set &X0, int64_t N, bool extreme, Rng &rng) {
    const Tensor P = priv_set_points(X0, N, extreme, rng);
    Tree tree{.nodes = P.data(), .history = {}, .n = std::size_t(P.shape()[1])};
    for (std::size_t i = 0; i < std::size_t(N); ++i) {
        tree.history.push_back(aux_row(tree.nodes, i, tree.n));
    }
    return tree;
}

/// One step of the tree: each run draws a target in the enlarged set R, continues the node
/// closest to it with every vertex of the input set and keeps the end closest to the target.
Tree aux_grow(const Tree &tree, const sets::Set &R, const alg::RandomRrt &alg,
              const std::optional<Tensor> &V, const SimulatePiece &simulate, Rng &rng) {
    // the scale of the distances: the radii of the box of R, plus eps
    const sets::Interval box = R->interval();
    std::vector<double> scale = ((box.sup() - box.inf()) * 0.5).data();
    for (double &s : scale) {
        s += machine_eps();
    }
    const int64_t nv = V ? V->shape()[0] : 1;
    Tree next{.nodes = {}, .history = {}, .n = tree.n};
    for (std::size_t i = 0; i < tree.history.size(); ++i) {
        // the target, the node closest to it, and one step with every vertex from there
        const std::vector<double> target = priv_set_points(R, 1, alg.vert_samp, rng).data();
        const std::size_t node = aux_nearest(target, tree.nodes, scale);
        const Tensor from =
            Tensor::like(box.inf(), aux_row(tree.nodes, node, tree.n), {1, int64_t(tree.n)})
                .tile({nv, 1});
        const std::vector<double> ends = simulate(from, V, alg.reach_step).points().back().data();
        const std::vector<double> end = aux_row(ends, aux_nearest(target, ends, scale), tree.n);
        // the run continues the history of the node
        next.nodes.insert(next.nodes.end(), end.begin(), end.end());
        next.history.push_back(tree.history[node]);
        next.history.back().insert(next.history.back().end(), end.begin(), end.end());
    }
    return next;
}

/// The runs of the tree at the steps 0, step, 2 step, ...
Trajectory aux_runs(const Tree &tree, std::size_t steps, double step, const Tensor &like) {
    std::vector<Tensor> points;
    std::vector<double> times;
    for (std::size_t k = 0; k < steps; ++k) {
        std::vector<double> rows;
        for (const std::vector<double> &h : tree.history) {
            const std::vector<double> x = aux_row(h, k, tree.n);
            rows.insert(rows.end(), x.begin(), x.end());
        }
        points.push_back(Tensor::like(like, rows, {int64_t(tree.history.size()), int64_t(tree.n)}));
        times.push_back(double(k) * step);
    }
    return Trajectory::from_points(points, times);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory priv_random_rrt(const ReachProblem<sets::Set> &problem, const alg::RandomRrt &alg,
                           int64_t N, Rng &rng, const SimulatePiece &simulate,
                           const ReachWithStep &reach) {
    // 1. the reachable set, and the vertices of the input set
    const ReachSet<> R = reach({.initial_set = aux_zonotope(*problem.initial_set),
                                .input_set = problem.input_set,
                                .t_final = problem.t_final},
                               alg.reach_step);
    const std::optional<Tensor> V =
        problem.input_set ? std::optional<Tensor>(problem.input_set->vertices()) : std::nullopt;
    // 2. the roots of the tree
    Tree tree = aux_roots(*problem.initial_set, N, alg.vert_samp, rng);
    // 3. per step, each run grows the tree towards a target in the enlarged set
    for (std::size_t k = 0; k + 1 < R.time_point.size(); ++k) {
        tree = aux_grow(tree, R.time_point[k].enlarge(alg.stretch_fac), alg, V, simulate, rng);
    }
    // 4. the runs at the steps
    return aux_runs(tree, R.time_point.size(), alg.reach_step, R.time_point[0].center());
}

} // namespace cora::dynamics::priv

// ---------------------------------------  END OF CODE  ---------------------------------------- //
