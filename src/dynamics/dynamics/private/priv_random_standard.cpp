// priv_random_standard - the runs of alg::RandomStandard: extreme and inner points, input pieces
//
// The first ceil(frac_vert * N) start points are extreme points of the initial set, the others
// points inside it. The horizon is cut into nr_const_inp pieces of equal length; in each piece
// the first floor(frac_inp_vert * N) runs take an extreme point of the input set as their input,
// the others a point inside it (no input without an input set). Each piece starts where the last
// one ended; the pieces are joined into one run per start point.
//
// Syntax:
//           Trajectory T = priv_random_standard(problem, alg, N, rng, simulate);
//
// Inputs:
//           problem - the problem of reach: initial_set, input_set (optional), t_final
//           alg - alg::RandomStandard
//           N - the number of runs, at least 1
//           rng - the random generator
//           simulate - the runs of one piece (SimulatePiece)
//
// Outputs:
//           T - the N runs, sampled as the pieces are
//
// See also: priv_random_gaussian, priv_random_rrt

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/private/priv_simulateStandard.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/random_standard.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "dynamics/dynamics/private/priv_simulate_random.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics::priv {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// N points of the set: the first `extreme` of them extreme points, the others inside.
Tensor aux_mixed_points(const sets::Set &S, int64_t N, int64_t extreme, Rng &rng) {
    std::vector<Tensor> parts;
    if (extreme > 0) {
        parts.push_back(priv_set_points(S, extreme, true, rng));
    }
    if (N - extreme > 0) {
        parts.push_back(priv_set_points(S, N - extreme, false, rng));
    }
    return parts.size() == 1 ? parts.front() : Tensor::concat(parts, 0);
}

/// The inputs of the pieces: the first `extreme` runs take corners of U; none without U.
std::vector<std::optional<Tensor>> aux_inputs(const ReachProblem<sets::Set> &problem, int64_t N,
                                              int64_t extreme, int64_t pieces, Rng &rng) {
    std::vector<std::optional<Tensor>> inputs;
    inputs.reserve(static_cast<std::size_t>(pieces));
    for (int64_t b = 0; b < pieces; ++b) {
        inputs.push_back(problem.input_set ? std::optional<Tensor>(aux_mixed_points(
                                                 sets::Set(*problem.input_set), N, extreme, rng))
                                           : std::nullopt);
    }
    return inputs;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory priv_random_standard(const ReachProblem<sets::Set> &problem,
                                const alg::RandomStandard &alg, int64_t N, Rng &rng,
                                const SimulatePiece &simulate) {
    // 1. the start points, the extreme ones first
    const auto n_vert = int64_t(std::ceil(double(N) * alg.frac_vert));
    const Tensor x0 = aux_mixed_points(*problem.initial_set, N, n_vert, rng);
    // 2. the input of every piece, the extreme ones in the first runs
    const auto n_inp_vert = int64_t(std::floor(double(N) * alg.frac_inp_vert));
    const std::vector<std::optional<Tensor>> inputs =
        aux_inputs(problem, N, n_inp_vert, alg.nr_const_inp, rng);
    // 3. the pieces, joined
    return priv_join_pieces(x0, inputs, problem.t_final, simulate);
}

} // namespace cora::dynamics::priv

// ---------------------------------------  END OF CODE  ---------------------------------------- //
