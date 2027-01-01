// priv_random_falsify - the runs of alg::RandomFalsify: extreme trajectories by falsification
//
// For each direction d the specification "d' y <= a" with a large a is falsified; the run of least
// robustness is the one that takes d' y farthest. Half of the directions are checked at all times,
// half at the final time.
//
// Syntax:
//           Trajectory traj = priv_random_falsify(problem, alg, N, rng, outputs, falsifier,
//             simulate);
//
// See also: random_falsify.h

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/private/priv_simulateFalsify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/random_falsify.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/specification/specification.h"
#include "dynamics/dynamics/private/priv_simulate_random.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics::priv {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The bound of the fake specification, far beyond any output.
constexpr double kFar = 1e6;

/// `count` directions in the outputs `dims` of q: the axes +-, at random if there are more of
/// them, else followed by random unit vectors.
std::vector<std::vector<double>> aux_directions(int64_t q, const std::vector<int64_t> &dims,
                                                int64_t count, Rng &rng) {
    std::vector<std::vector<double>> dirs;
    for (const double s : {1.0, -1.0}) {
        for (const int64_t i : dims) {
            std::vector<double> d(std::size_t(q), 0.0);
            d[std::size_t(i)] = s;
            dirs.push_back(d);
        }
    }
    // a random order of the axis directions
    for (std::size_t i = dirs.size(); i > 1; --i) {
        const auto j = std::size_t(rng.uniform(0.0, double(i)));
        std::swap(dirs[i - 1], dirs[std::min(j, i - 1)]);
    }
    if (std::ssize(dirs) > count) {
        dirs.resize(std::size_t(count));
        return dirs;
    }
    while (std::ssize(dirs) < count) {
        const std::vector<double> r = rng.normal(dims.size(), 1.0);
        const double len = std::sqrt(std::inner_product(r.begin(), r.end(), r.begin(), 0.0));
        if (len > 0) {
            std::vector<double> d(std::size_t(q), 0.0);
            for (std::size_t i = 0; i < dims.size(); ++i) {
                d[std::size_t(dims[i])] = r[i] / len;
            }
            dirs.push_back(d);
        }
    }
    return dirs;
}


// The runs ----------------------------------------------------------------------------------------

/// The runs of priv_random_falsify.
Trajectory aux_falsify_runs(const ReachProblem<sets::Set> &problem, const alg::RandomFalsify &alg,
                            int64_t N, Rng &rng, int64_t outputs, const Falsifier &falsifier,
                            const SimulatePiece &simulate) {
    // 1. the outputs of the directions
    std::vector<int64_t> dims = alg.dims;
    if (dims.empty()) {
        dims.resize(std::size_t(outputs));
        std::iota(dims.begin(), dims.end(), 0);
    }
    if (!std::all_of(dims.begin(), dims.end(), [&](int64_t i) { return i >= 0 && i < outputs; })) {
        CORA_FAIL(Error::wrong_value,
                  "dims must be outputs of the system (0 to " + std::to_string(outputs - 1) + ")");
    }
    // 2. half of the runs at all times, half at the final time
    const int64_t at_end = N / 2, at_all = N - at_end;
    const FalsifyProblem search{.initial_set = problem.initial_set,
                                .input_set = problem.input_set
                                                 ? std::optional<sets::Set>(*problem.input_set)
                                                 : std::nullopt,
                                .t_final = problem.t_final};
    std::vector<Tensor> x0, u;
    for (const bool end : {false, true}) {
        const auto dirs = aux_directions(outputs, dims, end ? at_end : at_all, rng);
        for (const std::vector<double> &d : dirs) {
            const Tensor c = (*problem.initial_set)->center();
            const Tensor A = Tensor::like(c, d, {1, outputs});
            const Tensor b = Tensor::like(c, std::vector<double>{kFar}, {1});
            specification::Specification spec =
                specification::Specification::safe_set(sets::Polytope(A, b));
            if (end) {
                spec = spec.with_time(problem.t_final, problem.t_final);
            }
            const FalsifyRun run = falsifier(search, spec);
            x0.push_back(run.x0);
            u.push_back(run.u);
        }
    }
    // 3. the runs, simulated together piece by piece
    const Tensor start = Tensor::stack(x0, 0);
    std::vector<std::optional<Tensor>> inputs;
    if (problem.input_set) {
        const Tensor U = Tensor::stack(u, 0); // (N, pieces, m)
        for (int64_t k = 0; k < U.size(1); ++k) {
            inputs.emplace_back(U.slice(1, k, k + 1).squeeze(1));
        }
    } else {
        inputs.assign(std::size_t(u.front().size(0)), std::nullopt);
    }
    return priv_join_pieces(start, inputs, problem.t_final, simulate);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory priv_random_falsify(const ReachProblem<sets::Set> &problem,
                               const alg::RandomFalsify &alg, int64_t N, Rng &rng, int64_t outputs,
                               const Falsifier &falsifier, const SimulatePiece &simulate) {
    // 1. a falsification per direction, then the runs
    return aux_falsify_runs(problem, alg, N, rng, outputs, falsifier, simulate);
}

} // namespace cora::dynamics::priv

// ---------------------------------------  END OF CODE  ---------------------------------------- //
