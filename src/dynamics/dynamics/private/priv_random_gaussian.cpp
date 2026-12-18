// priv_random_gaussian - the runs of alg::RandomGaussian: normal draws inside the sets
//
// The start points are normal draws inside the initial set, and in each of the nr_const_inp
// pieces of the horizon the inputs are normal draws inside the input set (no input without
// one), all with the confidence p_conf (priv_gaussian_points). Each piece starts where the last
// one ended; the pieces are joined into one run per start point.
//
// Syntax:
//           Trajectory T = priv_random_gaussian(problem, alg, N, rng, simulate);
//
// Inputs:
//           problem - the problem of reach: initial_set, input_set (optional), t_final
//           alg - alg::RandomGaussian
//           N - the number of runs, at least 1
//           rng - the random generator
//           simulate - the runs of one piece (SimulatePiece)
//
// Outputs:
//           T - the N runs, sampled as the pieces are
//
// See also: priv_random_standard, priv_gaussian_points

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/private/priv_simulateGaussian.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/random_gaussian.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "dynamics/dynamics/private/priv_simulate_random.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics::priv {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The inputs of the pieces: normal draws inside U; none without U.
std::vector<std::optional<Tensor>> aux_inputs(const ReachProblem<sets::Set> &problem, int64_t N,
                                              double p_conf, int64_t pieces, Rng &rng) {
    std::vector<std::optional<Tensor>> inputs;
    inputs.reserve(static_cast<std::size_t>(pieces));
    for (int64_t b = 0; b < pieces; ++b) {
        inputs.push_back(problem.input_set ? std::optional<Tensor>(priv_gaussian_points(
                                                 sets::Set(*problem.input_set), N, p_conf, rng))
                                           : std::nullopt);
    }
    return inputs;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory priv_random_gaussian(const ReachProblem<sets::Set> &problem,
                                const alg::RandomGaussian &alg, int64_t N, Rng &rng,
                                const SimulatePiece &simulate) {
    // 1. the start points
    const Tensor x0 = priv_gaussian_points(*problem.initial_set, N, alg.p_conf, rng);
    // 2. the input of every piece
    const std::vector<std::optional<Tensor>> inputs =
        aux_inputs(problem, N, alg.p_conf, alg.nr_const_inp, rng);
    // 3. the pieces, joined
    return priv_join_pieces(x0, inputs, problem.t_final, simulate);
}

} // namespace cora::dynamics::priv

// ---------------------------------------  END OF CODE  ---------------------------------------- //
