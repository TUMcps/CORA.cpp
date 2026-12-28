// test_markov_chain_property - random chains against counting, box volumes and matrix powers
//
//   PROPERTY   build counts the points in the cells; build_reach shares the volume of boxes;
//              stretch gives the powers of the matrices; joint gives a step of simulate; the
//              matrices given back are those given

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// PROPERTY: discrDynamics/@markovchain/build.m
// PROPERTY: discrDynamics/@markovchain/private/priv_transitionProbability.m
// PROPERTY: discrDynamics/@markovchain/build_reach.m
// PROPERTY: discrDynamics/@markovchain/private/priv_transitionFraction.m
// PROPERTY: discrDynamics/@markovchain/private/priv_transitionProbability_reach.m
// PROPERTY: discrDynamics/@markovchain/stretch.m
// PROPERTY: discrDynamics/@markovchain/convertTransitionMatrix.m
// PROPERTY: discrDynamics/@markovchain/get.m
// CORA: discrDynamics/@markovchain/build.m
// CORA: discrDynamics/@markovchain/private/priv_transitionProbability.m
// CORA: discrDynamics/@markovchain/build_reach.m
// CORA: discrDynamics/@markovchain/private/priv_transitionFraction.m
// CORA: discrDynamics/@markovchain/private/priv_transitionProbability_reach.m
// CORA: discrDynamics/@markovchain/stretch.m
// CORA: discrDynamics/@markovchain/convertTransitionMatrix.m
// CORA: discrDynamics/@markovchain/get.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/rng.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vector = std::vector<double>;

/// Cells of the width 1 over [0, 3] x [0, 2]; the states are the outside and 6 cells.
Partition aux_field() { return Partition(Tensor({{0.0, 3.0}, {0.0, 2.0}}), {3, 2}); }

constexpr int kStates = 7;

/// The state of the point: 0 outside, else 1 + i + 3 j of its cell (i, j).
int aux_state(double x, double y) {
    if (x < 0 || x > 3 || y < 0 || y > 2) {
        return 0;
    }
    return 1 + int(x) + 3 * int(y);
}

/// The column of the cell of a matrix of transitions.
Vector aux_column(const SparseMatrix &M, int cell) {
    return M.dense().slice(1, cell + 1, cell + 2).data();
}

/// build: the shares of random points by counting.
void aux_build(Rng &rng, const std::string &name) {
    MarkovChain chain(aux_field());
    const int cell = int(rng.uniform(0.0, 6.0)), count = 50;
    Vector points[2], shares[2];
    for (int k = 0; k < 2; ++k) {
        shares[k].assign(kStates, 0.0);
        for (int i = 0; i < count; ++i) {
            const double x = rng.uniform(-0.5, 3.5), y = rng.uniform(-0.5, 2.5);
            points[k].insert(points[k].end(), {x, y});
            shares[k][std::size_t(aux_state(x, y))] += 1.0 / count;
        }
    }
    chain.build(Tensor::from_data(points[0], {count, 2}), Tensor::from_data(points[1], {count, 2}),
                0, cell);
    check(close(vec(aux_column(chain.T(0), cell)), shares[0], 1e-12) &&
              close(vec(aux_column(chain.OT(0), cell)), shares[1], 1e-12),
          name + ": build counts");
}

/// The share of the box [lo, hi] in every state.
Vector aux_shares(const Vector &lo, const Vector &hi) {
    const auto overlap = [](double a, double b, double c, double d) {
        return std::max(0.0, std::min(b, d) - std::max(a, c));
    };
    const double volume = (hi[0] - lo[0]) * (hi[1] - lo[1]);
    Vector out(kStates, 0.0);
    double inside = 0;
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 3; ++i) {
            const double v = overlap(lo[0], hi[0], i, i + 1) * overlap(lo[1], hi[1], j, j + 1);
            out[std::size_t(1) + std::size_t(i) + std::size_t(3) * std::size_t(j)] = v / volume;
            inside += v / volume;
        }
    }
    out[0] = 1 - inside;
    return out;
}

/// build_reach: one random box per branch, weighted by its volume.
void aux_build_reach(Rng &rng, const std::string &name) {
    MarkovChain chain(aux_field());
    std::vector<ReachSet<>> branches(2);
    Vector expected(kStates, 0.0);
    double total = 0;
    std::vector<Vector> shares;
    Vector volumes;
    // a random box per branch, its shares by interval overlaps
    for (ReachSet<> &R : branches) {
        const Vector c = {rng.uniform(0.0, 3.0), rng.uniform(0.0, 2.0)};
        const Vector r = {rng.uniform(0.1, 0.8), rng.uniform(0.1, 0.8)};
        R.time_point = {Zonotope(vec(c), Tensor({{r[0], 0.0}, {0.0, r[1]}}))};
        R.time_interval = R.time_point;
        shares.push_back(aux_shares({c[0] - r[0], c[1] - r[1]}, {c[0] + r[0], c[1] + r[1]}));
        volumes.push_back(4 * r[0] * r[1]);
        total += volumes.back();
    }
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t s = 0; s < kStates; ++s) {
            expected[s] += shares[b][s] * volumes[b] / total;
        }
    }
    const int cell = int(rng.uniform(0.0, 6.0));
    chain.build_reach(branches, 0, cell);
    check(close(vec(aux_column(chain.T(0), cell)), expected, 1e-9) &&
              close(vec(aux_column(chain.OT(0), cell)), expected, 1e-9),
          name + ": build_reach shares the volume");
}

/// A random matrix (7, 7) whose columns are probabilities.
Tensor aux_stochastic(Rng &rng) {
    Vector M = rng.uniform(kStates * kStates, 0.0, 1.0);
    for (int j = 0; j < kStates; ++j) {
        double sum = 0;
        for (int i = 0; i < kStates; ++i) {
            sum += M[std::size_t(i) * std::size_t(kStates) + std::size_t(j)];
        }
        for (int i = 0; i < kStates; ++i) {
            M[std::size_t(i) * std::size_t(kStates) + std::size_t(j)] /= sum;
        }
    }
    return Tensor::from_data(M, {kStates, kStates});
}

/// get, stretch and joint of a chain of two random inputs.
void aux_matrices(Rng &rng, const std::string &name) {
    std::vector<Tensor> T, OT;
    std::vector<SparseMatrix> sparse_T, sparse_OT;
    for (int u = 0; u < 2; ++u) {
        T.push_back(aux_stochastic(rng));
        OT.push_back(aux_stochastic(rng));
        sparse_T.push_back(SparseMatrix::from_dense(T.back()));
        sparse_OT.push_back(SparseMatrix::from_dense(OT.back()));
    }
    const MarkovChain chain(aux_field(), sparse_T, sparse_OT);
    const int factor = 2 + int(rng.uniform(0.0, 3.0));
    const MarkovChain long_step = chain.stretch(factor);
    for (int u = 0; u < 2; ++u) {
        check(close(chain.T(u).dense(), T[std::size_t(u)], 1e-12) &&
                  close(chain.OT(u).dense(), OT[std::size_t(u)], 1e-12),
              name + ": the matrices given");
        // T^factor, and the mean of OT T^i over the steps
        Tensor power = T[std::size_t(u)].eye_like(kStates);
        Tensor mean = power * 0.0;
        for (int i = 0; i < factor; ++i) {
            mean = mean + OT[std::size_t(u)].matmul(power) * (1.0 / factor);
            power = T[std::size_t(u)].matmul(power);
        }
        check(close(long_step.T(u).dense(), power, 1e-10) &&
                  close(long_step.OT(u).dense(), mean, 1e-10),
              name + ": stretch");
    }
    // a step of the chain of the pairs, from random probabilities
    const JointChain J = chain.joint(rng.uniform(0.1, 1.0));
    Vector p = rng.uniform(kStates, 0.0, 1.0), inputs = rng.uniform(2, 0.0, 1.0);
    double sum = 0;
    for (const double v : p) {
        sum += v;
    }
    for (double &v : p) {
        v /= sum;
    }
    const double both = inputs[0] + inputs[1];
    inputs = {inputs[0] / both, inputs[1] / both};
    const MarkovProblem problem{
        .initial_probability = vec(p), .initial_inputs = vec(inputs), .gamma = 0.5, .steps = 1};
    const MarkovDistributions P = chain.simulate(problem);
    const JointChain H = chain.joint(0.5);
    const Tensor pairs = P.time_point[0].reshape({2 * kStates, 1});
    check(close(P.time_point[1].reshape({2 * kStates, 1}),
                H.gamma.dense().matmul(H.T.dense().matmul(pairs)), 1e-10) &&
              close(P.time_interval[0].reshape({2 * kStates, 1}), H.OT.dense().matmul(pairs),
                    1e-10) &&
              close(J.projection.dense().matmul(pairs).squeeze(1), p, 1e-10),
          name + ": a step of the joint chain");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    for (int seed = 1; seed <= 8; ++seed) {
        const std::string name = "seed " + std::to_string(seed);
        test::run_case(name, [&] {
            aux_build(rng, name);
            aux_build_reach(rng, name);
            aux_matrices(rng, name);
        });
    }
    return test::finish("markov_chain property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
