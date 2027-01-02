// priv_simulate_random - the samplings of simulate_random that every continuous system shares
//
// The drivers of alg::RandomStandard, alg::RandomGaussian and alg::RandomRrt: they draw the start
// points and the inputs and run a system through callbacks, so LinearSys and NonlinearSys share
// them. A piece runs the system from start points with constant inputs over a duration; the
// reachable set of RRT comes from the system's default reach algorithm.
//
// See also: random_standard.h, random_gaussian.h, random_rrt.h

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the declarations of the drivers, whose files carry the CORA tags

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/random_falsify.h"
#include "cora/dynamics/dynamics/algorithms/random_gaussian.h"
#include "cora/dynamics/dynamics/algorithms/random_rrt.h"
#include "cora/dynamics/dynamics/algorithms/random_standard.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace cora::dynamics::priv {
/// The runs from the start points x0 (N, n) with the constant inputs u (N, m; none without input)
/// over `duration`, sampled from time 0.
using SimulatePiece =
    std::function<Trajectory(const Tensor &x0, const std::optional<Tensor> &u, double duration)>;

/// The reachable set of a problem with the step `step`.
using ReachWithStep = std::function<ReachSet<>(const ReachProblem<> &problem, double step)>;

/// N points of a set as rows (N, n): extreme points (on the boundary) or points inside it.
Tensor priv_set_points(const sets::Set &S, int64_t N, bool extreme, Rng &rng);

/// The runs from x0 (N, n) through the pieces of equal length over t_final, piece b with the
/// constant inputs inputs[b] (N, m; none without input), each starting where the last one ended.
Trajectory priv_join_pieces(const Tensor &x0, const std::vector<std::optional<Tensor>> &inputs,
                            double t_final, const SimulatePiece &simulate);

/// The runs of alg::RandomStandard.
Trajectory priv_random_standard(const ReachProblem<sets::Set> &problem,
                                const alg::RandomStandard &alg, int64_t N, Rng &rng,
                                const SimulatePiece &simulate);

/// The runs of alg::RandomGaussian.
Trajectory priv_random_gaussian(const ReachProblem<sets::Set> &problem,
                                const alg::RandomGaussian &alg, int64_t N, Rng &rng,
                                const SimulatePiece &simulate);

/// The runs of alg::RandomRrt.
Trajectory priv_random_rrt(const ReachProblem<sets::Set> &problem, const alg::RandomRrt &alg,
                           int64_t N, Rng &rng, const SimulatePiece &simulate,
                           const ReachWithStep &reach);

/// The run of falsify for one specification of the search problem.
using Falsifier = std::function<FalsifyRun(const FalsifyProblem &search,
                                           const specification::Specification &spec)>;

/// The runs of alg::RandomFalsify of a system with `outputs` outputs.
Trajectory priv_random_falsify(const ReachProblem<sets::Set> &problem,
                               const alg::RandomFalsify &alg, int64_t N, Rng &rng, int64_t outputs,
                               const Falsifier &falsifier, const SimulatePiece &simulate);

} // namespace cora::dynamics::priv

// ---------------------------------------  END OF CODE  ---------------------------------------- //
