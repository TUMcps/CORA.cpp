// test_markov_chain_simulation_property - the traffic simulation on random chains
//
// On random column-stochastic chains: the probabilities stay probabilities, the states of every
// input move by the matrices of the input, limits leave no share at a refused input, a chain keeps
// its matrices, the marginals and means are those of a direct sum over the cells, a followed path
// holds the cells its boxes meet, the limits of an interaction and of a speed profile are what
// their definitions say, and crossing and lane changes keep the whole probability. The car
// abstractions never move a car backwards.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/simulation.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/get.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/set.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/initialProbability.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/simulate.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/simulateOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_autonomousDriving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_autonomousDrivingOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_autonomousDrivingOptimizedPosOnly.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_avgVelocityOnPath.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_combine.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_combineOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_driving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_drivingOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_freeDriving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_freeDrivingOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_gammaMatrix.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_inputDist.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_inputDistOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangeEvolution.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangeProbability.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangeProbabilityOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChanging.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_motivation.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_motivationOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_project.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_roadCrossing.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDriving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDrivingOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_speedRestriction.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_vehicleFollowing.m
// CORA: discrDynamics/@markovchain/markovchain.m
// CORA: discrDynamics/@markovchain/private/priv_roadTransitionCopying.m
// CORA: discrDynamics/ProbOccupancyPrediction/start_carReach.m
// CORA: discrDynamics/ProbOccupancyPrediction/start_carReach_reach.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/simulation.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/get.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/set.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/initialProbability.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/simulate.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/simulateOptimized.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_autonomousDriving.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_autonomousDrivingOptimized.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_autonomousDrivingOptimizedPosOnly.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_avgVelocityOnPath.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_combine.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_combineOptimized.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_driving.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_drivingOptimized.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_freeDriving.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_freeDrivingOptimized.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_gammaMatrix.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_inputDist.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_inputDistOptimized.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangeEvolution.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangeProbability.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangeProbabilityOptimized.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChanging.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_motivation.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_motivationOptimized.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_project.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_roadCrossing.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDriving.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDrivingOptimized.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_speedRestriction.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_vehicleFollowing.m
// PROPERTY: discrDynamics/@markovchain/markovchain.m
// PROPERTY: discrDynamics/@markovchain/private/priv_roadTransitionCopying.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/start_carReach.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/start_carReach_reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/markov_chain/traffic.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/dynamics/road/car_model.h"
#include "cora/global/rng.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "dynamics/markov_chain/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vector = std::vector<double>;

/// 6 positions over [0, 60] and 3 velocities over [0, 15], the first dimension fastest.
constexpr int64_t kPos = 6, kVel = 3, kStates = kPos * kVel + 1;

Partition road() { return Partition(Tensor({{0.0, 60.0}, {0.0, 15.0}}), {kPos, kVel}); }

/// Random probabilities of n entries, each at least 1 / (3 n).
Vector distribution(Rng &rng, std::size_t n) {
    Vector p = rng.uniform(n, 0.5, 1.5);
    double sum = 0;
    for (const double v : p) {
        sum += v;
    }
    for (double &v : p) {
        v /= sum;
    }
    return p;
}

/// A random chain: every column of T and OT of every input is a random distribution over the
/// state itself and the next position.
struct Random {
    MarkovChain chain;
    std::vector<Vector> T, OT; ///< dense (states, states), row by row, per input
};

Random random_chain(Rng &rng, int64_t m) {
    std::vector<SparseMatrix> T, OT;
    std::vector<Vector> dense_T, dense_OT;
    const auto n = std::size_t(kStates);
    for (int64_t u = 0; u < m; ++u) {
        for (const bool during : {false, true}) {
            Vector M(n * n, 0.0);
            for (std::size_t j = 0; j < n; ++j) {
                const std::size_t next = j == 0 || j % kPos == 0 ? 0 : j + 1;
                const double a = next == j ? 0.0 : rng.uniform(0.0, 1.0);
                M[j * n + j] += 1 - a;
                M[next * n + j] += a;
            }
            // the chain holds the same matrices
            const SparseMatrix S =
                SparseMatrix::from_dense(Tensor::from_data(M, {kStates, kStates}));
            (during ? OT : T).push_back(S);
            (during ? dense_OT : dense_T).push_back(M);
        }
    }
    return {{road(), T, OT}, dense_T, dense_OT};
}

MarkovProblem random_problem(Rng &rng, int64_t m, int64_t steps) {
    return {.initial_probability = vec(distribution(rng, std::size_t(kStates))),
            .initial_inputs = vec(distribution(rng, std::size_t(m))),
            .gamma = rng.uniform(0.1, 3.0),
            .steps = steps};
}

/// sum_u M_u p[:, u], the probability of the states after the step, from p (states, m).
Vector moved(const std::vector<Vector> &M, const Vector &p) {
    const std::size_t m = M.size(), n = p.size() / m;
    Vector out(n, 0.0);
    for (std::size_t u = 0; u < m; ++u) {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                out[i] += M[u][i * n + j] * p[j * m + u];
            }
        }
    }
    return out;
}

bool is_distribution(const Tensor &p) {
    return p.min().item() >= -1e-15 && close(p.sum().item(), 1.0, 1e-12);
}

/// The chain keeps its matrices; simulate moves the states of every input by them and keeps the
/// whole probability; limits leave nothing at a refused input.
void random_chains_move_their_probabilities() {
    Rng rng(61);
    for (int t = 0; t < 8; ++t) {
        const int64_t m = 2 + t % 3, steps = 1 + t % 4;
        const Random R = random_chain(rng, m);
        check(R.chain.nr_of_states() == kStates && R.chain.nr_of_inputs() == m &&
                  R.chain.field().nr_of_cells() == kStates - 1,
              "markovchain: states, inputs and partition");
        for (int64_t u = 0; u < m; ++u) {
            check(close(R.chain.T(u).dense(),
                        Tensor::from_data(R.T[std::size_t(u)], {kStates, kStates})) &&
                      close(R.chain.OT(u).dense(),
                            Tensor::from_data(R.OT[std::size_t(u)], {kStates, kStates})),
                  "markovchain: its matrices");
        }
        check(MarkovChain(road()).nr_of_inputs() == 0, "markovchain: no inputs yet");
        // free and limited runs
        MarkovProblem problem = random_problem(rng, m, steps);
        const MarkovDistributions P = R.chain.simulate(problem);
        check(P.time_point.size() == std::size_t(steps) + 1 &&
                  P.time_interval.size() == std::size_t(steps),
              "simulation: a set per time and step");
        for (std::size_t k = 0; k < P.time_interval.size(); ++k) {
            check(is_distribution(P.time_point[k + 1]) && is_distribution(P.time_interval[k]),
                  "simulation: probabilities");
            const Vector p = P.time_point[k].data();
            check(close(P.time_point[k + 1].sum(1), moved(R.T, p), 1e-12),
                  "driving: the states move by T");
            check(close(P.time_interval[k].sum(1), moved(R.OT, p), 1e-12),
                  "driving: the states over the step move by OT");
        }
        // the highest input is refused in the odd states
        Vector limits(std::size_t(kStates * m), 1.0);
        for (int64_t s = 1; s < kStates; s += 2) {
            limits[std::size_t(s * m + m - 1)] = 0.0;
        }
        problem.input_limits = Tensor::from_data(limits, {kStates, m});
        const MarkovDistributions L = R.chain.simulate(problem);
        const Vector end = L.time_point.back().data();
        bool refused = true;
        for (int64_t s = 1; s < kStates; s += 2) {
            refused = refused && end[std::size_t(s * m + m - 1)] == 0.0;
        }
        check(refused && is_distribution(L.time_point.back()), "driving: the limits of the states");
    }
}

/// The weights of the change of the inputs: column j proportional to 1 / ((i - j)^2 + gamma).
void input_changes_follow_the_distance() {
    Rng rng(62);
    for (int t = 0; t < 8; ++t) {
        const int64_t m = 1 + t % 5;
        const double gamma = rng.uniform(0.05, 4.0);
        const Vector G = priv_input_change(m, gamma).data();
        for (int64_t j = 0; j < m; ++j) {
            double sum = 0;
            for (int64_t i = 0; i < m; ++i) {
                sum += G[std::size_t(i * m + j)];
                check(close(G[std::size_t(i * m + j)] * (double((i - j) * (i - j)) + gamma),
                            G[std::size_t(j * m + j)] * gamma, 1e-12),
                      "gammaMatrix: the weight by the distance of the inputs");
            }
            check(close(sum, 1.0, 1e-12), "gammaMatrix: a column sums to 1");
        }
    }
}

/// The marginal and the conditional mean are the sums over the cells with their centers.
void marginals_and_means_are_sums_over_cells() {
    Rng rng(63);
    const Random R = random_chain(rng, 2);
    for (int t = 0; t < 6; ++t) {
        const Vector p = distribution(rng, std::size_t(kStates));
        Vector x(kPos, 0.0), v(kVel, 0.0), sum(kPos, 0.0);
        for (int64_t c = 0; c < kStates - 1; ++c) {
            const double mass = p[std::size_t(c + 1)];
            x[std::size_t(c % kPos)] += mass;
            // the row of speeds of the cell
            const int64_t speed = c / kPos;
            v[std::size_t(speed)] += mass;
            sum[std::size_t(c % kPos)] += mass * (2.5 + 5.0 * double(speed));
        }
        check(close(R.chain.marginal(vec(p), 0), x, 1e-12) &&
                  close(R.chain.marginal(vec(p), 1), v, 1e-12),
              "project: the marginals");
        for (std::size_t s = 0; s < sum.size(); ++s) {
            sum[s] /= x[s];
        }
        check(close(R.chain.mean_along({vec(p), vec(p)}, 1, 0), sum, 1e-12),
              "avgVelocityOnPath: the mean velocity of every position");
    }
}

/// The probability of a box is the share of its area in every cell; a followed path gives the
/// state probability of the box at each time to the input of the step.
void sets_and_paths_give_their_shares() {
    Rng rng(64);
    const Random R = random_chain(rng, 3);
    for (int t = 0; t < 8; ++t) {
        const Vector lo{rng.uniform(1.0, 30.0), rng.uniform(0.5, 6.0)},
            hi{lo[0] + rng.uniform(1.0, 25.0), lo[1] + rng.uniform(1.0, 8.0)};
        const Vector p = R.chain.initial_probability(Interval(vec(lo), vec(hi))).data();
        const double area = (hi[0] - lo[0]) * (hi[1] - lo[1]);
        for (int64_t c = 0; c < kStates - 1; ++c) {
            const int64_t speed = c / kPos;
            const double x = 10.0 * double(c % kPos), v = 5.0 * double(speed);
            const double w = std::max(0.0, std::min(hi[0], x + 10) - std::max(lo[0], x)),
                         h = std::max(0.0, std::min(hi[1], v + 5) - std::max(lo[1], v));
            check(close(p[std::size_t(c + 1)], w * h / area, 1e-9),
                  "initialProbability: the share of the box in the cell");
        }
        // the path with one step
        const int64_t u = t % 3;
        const Vector a{rng.uniform(5.0, 25.0), 7.0}, b{a[0] + 20.0, 7.0}, r{1.0, 0.5};
        Vector points = a;
        points.insert(points.end(), b.begin(), b.end());
        const MarkovDistributions P =
            R.chain.follow(Tensor::from_data(points, {2, 2}), vec(r), {u});
        const Vector at =
            R.chain.initial_probability(Interval(vec({a[0] - 1, 6.5}), vec({a[0] + 1, 7.5})))
                .data();
        const Vector over =
            R.chain.initial_probability(Interval(vec({a[0] - 1, 6.5}), vec({b[0] + 1, 7.5})))
                .data();
        const Vector now = P.time_point[0].data(), step = P.time_interval[0].data();
        bool same = true;
        for (std::size_t s = 0; s < at.size(); ++s) {
            for (std::size_t i = 0; i < 3; ++i) {
                same = same && close(now[3 * s + i], int64_t(i) == u ? at[s] : 0.0) &&
                       close(step[3 * s + i], int64_t(i) == u ? over[s] : 0.0);
            }
        }
        check(same, "autonomousDriving: the boxes of the path at the input of the step");
    }
}

/// The limits of the pairs are the interaction matrix applied to the other vehicle, step by step.
void interactions_are_matrix_products() {
    Rng rng(65);
    for (int t = 0; t < 4; ++t) {
        const std::size_t states = 4, m = 2, n = states * m;
        const Vector theta = rng.uniform(n * n, 0.0, 0.2);
        std::vector<Tensor> other;
        std::vector<Vector> data;
        for (int k = 0; k < 3; ++k) {
            data.push_back(distribution(rng, n));
            other.push_back(Tensor::from_data(data.back(), {int64_t(states), int64_t(m)}));
        }
        const Tensor L =
            interaction_limits(Tensor::from_data(theta, {int64_t(n), int64_t(n)}), other, 2);
        Vector want;
        // the product by hand, step by step
        for (std::size_t k = 0; k < 2; ++k) {
            for (std::size_t r = 0; r < n; ++r) {
                double sum = 0;
                for (std::size_t c = 0; c < n; ++c) {
                    sum += theta[r * n + c] * data[k][c];
                }
                want.push_back(sum);
            }
        }
        check(L.shape() == Shape{2, int64_t(states), int64_t(m)} && close(L, want, 1e-12),
              "vehicleFollowing: the matrix times the pairs of every step");
    }
}

/// The share of the drivers that may take an input falls with the input and grows with the speed
/// limit; a limit that no state reaches allows every input.
void speed_limits_allow_the_safe_inputs() {
    const Partition inputs(Tensor({{-1.0, 1.0}}), {4});
    Rng rng(66);
    for (int t = 0; t < 4; ++t) {
        const double limit = rng.uniform(4.0, 12.0);
        const Vector L = speed_restriction(road(), inputs, 0.5, constant_profile(limit)).data();
        const Vector more =
            speed_restriction(road(), inputs, 0.5, constant_profile(limit + 3)).data();
        const Vector free = speed_restriction(road(), inputs, 0.5, constant_profile(100)).data();
        check(int64_t(L.size()) == kStates * 4, "speedRestriction: a share per state and input");
        for (std::size_t k = 0; k < L.size(); ++k) {
            check(L[k] >= -1e-12 && L[k] <= more[k] + 1e-12 && more[k] <= 1 + 1e-12,
                  "speedRestriction: a faster profile allows no less");
            check(k % 4 == 0 || L[k] <= L[k - 1] + 1e-12,
                  "speedRestriction: a higher input no more than a lower one");
            check(k < 4 || close(free[k], 1.0, 1e-12), "speedRestriction: a limit far away");
        }
        // the lowest input is always allowed
        for (std::size_t s = 0; s < std::size_t(kStates); ++s) {
            check(close(L[4 * s], 1.0, 1e-12), "speedRestriction: the lowest input");
        }
    }
}

/// Crossing and changing lanes move probability between two vehicles' states and lose none; a
/// probability of 0 leaves the approach as it is, a rate of nearly 0 the lane of the start.
void crossings_and_lane_changes_keep_the_probability() {
    Rng rng(67);
    const int64_t m = 4, steps = 4, pairs = kStates * m;
    for (int t = 0; t < 3; ++t) {
        const Random R = random_chain(rng, m);
        const MarkovProblem problem = random_problem(rng, m, steps);
        // limits of a vehicle ahead: a share of at least 1/2 for every pair
        const Tensor theta =
            Tensor::from_data(rng.uniform(std::size_t(pairs * pairs), 0.5, 1.0), {pairs, pairs});
        const double p = rng.uniform(0.2, 0.8);
        CrossingOptions crossing{.segment = 3, .probability = Vector(std::size_t(steps), p)};
        const MarkovDistributions C = road_crossing(R.chain, problem, theta, crossing);
        check(C.time_point.size() == std::size_t(steps) + 1, "roadCrossing: a set per time");
        for (const Tensor &q : C.time_point) {
            check(is_distribution(q), "roadCrossing: the whole probability");
        }
        crossing.probability.assign(std::size_t(steps), 0.0);
        const MarkovDistributions none = road_crossing(R.chain, problem, theta, crossing);
        check(!close(none.time_point.back(), C.time_point.back(), 1e-6),
              "roadCrossing: the crossing takes the accelerating input");
        // the lanes
        std::vector<Tensor> empty(
            std::size_t(steps),
            Tensor::from_data(Vector(std::size_t(pairs), 1.0 / double(pairs)), {kStates, m}));
        const LaneChangeTraffic others{empty, empty, empty};
        LaneChangeOptions options{.front_weights = {0, 1, 2, 3},
                                  .behind_weights = {0, 0, 1, 1},
                                  .rate = 0.3,
                                  .duration = 1.5,
                                  .step = 0.5};
        const LaneChange L = lane_change(R.chain, problem, theta, others, options);
        double left = 1;
        for (std::size_t k = 0; k < std::size_t(steps); ++k) {
            const double q = L.probability[k];
            check(q > 0 && q < 1, "laneChangeProbability: between 0 and 1");
            left *= 1 - q;
            check(close(L.left.time_point[k + 1].sum().item(), left, 1e-10) &&
                      close(L.right.time_point[k + 1].sum().item(), 1 - left, 1e-10),
                  "laneChanging: the share that changes leaves the left lane");
            // the stages of 3 steps of a change
            const Vector stage = L.stage.slice(0, int64_t(k), int64_t(k) + 1).data();
            double sum = 0;
            for (const double s : stage) {
                sum += s;
            }
            check(stage.size() == 4 && close(stage[0], left, 1e-12) && close(sum, 1.0, 1e-12),
                  "laneChangeEvolution: the stages");
        }
        check(close(L.stage.slice(0, 0, 1).data()[1], L.probability[0], 1e-12),
              "laneChangeEvolution: the first stage");
        // without motivation to go there is no change
        options.front_weights = {0, 0, 0, 0};
        const LaneChange stay = lane_change(R.chain, problem, theta, others, options);
        check(stay.probability.back() == 0.0 && stay.right.time_point.back().sum().item() == 0.0,
              "motivation: without weights no change");
    }
}

/// A column of the first position copied along the road: the same moves from every position, what
/// passes the end to the outside.
void road_columns_are_copied() {
    Rng rng(68);
    for (int t = 0; t < 6; ++t) {
        MarkovChain chain(road());
        const int64_t cell = kPos * (t % kVel);
        Vector ends, during;
        for (int k = 0; k < 30; ++k) {
            ends.insert(ends.end(), {rng.uniform(0.0, 25.0), rng.uniform(0.0, 15.0)});
            during.insert(during.end(), {rng.uniform(0.0, 25.0), rng.uniform(0.0, 15.0)});
        }
        chain.build4road(Tensor::from_data(ends, {30, 2}), Tensor::from_data(during, {30, 2}), 0,
                         cell);
        const Vector T = chain.T(0).dense().data();
        const auto n = std::size_t(kStates);
        const auto first = std::size_t(cell) + 1;
        // the columns of the other positions are the first one, moved
        for (std::size_t shift = 1; shift < std::size_t(kPos); ++shift) {
            Vector want(n, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                const bool stays = i > 0 && (i - 1) % kPos + shift < std::size_t(kPos);
                want[stays ? i + shift : 0] += T[i * n + first];
            }
            bool same = true;
            for (std::size_t i = 0; i < n; ++i) {
                same = same && close(T[i * n + first + shift], want[i], 1e-12);
            }
            check(same, "roadTransitionCopying: the column of another position");
        }
    }
}

/// Neither car abstraction moves a car backwards, and every filled column is a distribution.
void cars_move_forward() {
    Rng rng(69);
    CarParameters p;
    p.segment_length = rng.uniform(4.5, 6.0);
    p.position_segments = 4;
    p.velocity_segments = 4;
    p.input_segments = 2;
    const std::vector<CarAbstraction> both{start_car_reach(p), start_car_reach_reach(p)};
    for (const CarAbstraction &A : both) {
        const auto n = std::size_t(A.chain.nr_of_states());
        const auto positions = std::size_t(p.position_segments);
        check(A.chain.nr_of_inputs() == 2 && n == 17 && A.interaction.size(0) == int64_t(2 * n),
              "start_carReach: the cells and inputs of the parameters");
        for (int64_t u = 0; u < 2; ++u) {
            // every column of the end and the interval matrices
            for (const Vector &T : {A.chain.T(u).dense().data(), A.chain.OT(u).dense().data()}) {
                for (std::size_t j = 1; j < n; ++j) {
                    double sum = 0;
                    for (std::size_t i = 0; i < n; ++i) {
                        sum += T[i * n + j];
                        const bool back = i > 0 && (i - 1) % positions < (j - 1) % positions;
                        check(!back || T[i * n + j] == 0.0, "start_carReach: no way back");
                    }
                    check(close(sum, 1.0, 1e-6), "start_carReach: a distribution per cell");
                }
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    random_chains_move_their_probabilities();
    input_changes_follow_the_distance();
    marginals_and_means_are_sums_over_cells();
    sets_and_paths_give_their_shares();
    interactions_are_matrix_products();
    speed_limits_allow_the_safe_inputs();
    crossings_and_lane_changes_keep_the_probability();
    road_columns_are_copied();
    cars_move_forward();
    return test::finish("markov_chain simulation");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
