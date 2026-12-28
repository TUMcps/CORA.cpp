// test_lean_markov_drive - the simulation of a driven Markov chain and its marginals
//
// CORALean runs CORA.cpp's sums once, generic in the scalar, and proves them at the reals: a step
// moves the states by the chain of their input and then changes the input inside every state
// without creating or losing probability (`MarkovChain.driveStepFloat_keeps`), the weights of the
// change are `Gamma` (`inputChangeFloat_eq`), a marginal is the sum over the cells of its segment
// (`marginalFloat_eq`). Bit for bit; a certificate of the kind `reals`.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: discrDynamics/ProbOccupancyPrediction/@simulation/simulation.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@simulation/simulate.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@simulation/simulateOptimized.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_driving.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_drivingOptimized.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDriving.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDrivingOptimized.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_freeDriving.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_freeDrivingOptimized.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_inputDist.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_inputDistOptimized.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_combine.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_combineOptimized.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_gammaMatrix.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_project.m [reals]


// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
namespace oracle = test::oracle;
using oracle::wire;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kBound = 1e-300; ///< CORA.cpp's bound of a denominator (numerics::kTiny)

/// The dividers of the partition as operands.
std::vector<lean::Tensor> aux_dividers(const Partition &C) {
    std::vector<lean::Tensor> out;
    for (const std::vector<double> &d : C.dividers()) {
        out.emplace_back(Tensor::from_data(d, {int64_t(d.size()), 1}));
    }
    return out;
}

/// Columns of states - 1 cells and the outside, shares that round, and a column without any.
SparseMatrix aux_matrix(oracle::Random &rnd, int64_t states) {
    std::vector<double> data(std::size_t(states * states), 0.0);
    for (int64_t j = 0; j < states; ++j) {
        double sum = 0;
        std::vector<double> column(static_cast<std::size_t>(states), 0.0);
        for (int64_t i = 0; i < states; ++i) {
            column[std::size_t(i)] = rnd.uniform(0.0, 1.0) < 0.5 ? rnd.uniform(0.0, 1.0) : 0.0;
            sum += column[std::size_t(i)];
        }
        // every column has an entry, so that a longer step can pass every state
        if (sum == 0) {
            column[std::size_t(j)] = sum = 1;
        }
        for (int64_t i = 0; i < states; ++i) {
            data[std::size_t(i * states + j)] = column[std::size_t(i)] / sum;
        }
    }
    return SparseMatrix::from_dense(Tensor::from_data(data, {states, states}));
}

/// A probability vector with zeros.
Tensor aux_probability(oracle::Random &rnd, int64_t n) {
    std::vector<double> p(static_cast<std::size_t>(n), 0.0);
    double sum = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        p[i] = i % 3 == 2 ? 0.0 : rnd.uniform(0.0, 1.0);
        sum += p[i];
    }
    for (double &x : p) {
        x /= sum;
    }
    return Tensor::from_data(p, {n});
}

/// The tensors of the reply against those of CORA.cpp, one per time.
void aux_same_times(const std::string &what, const std::vector<Tensor> &mine,
                    const std::vector<lean::Tensor> &theirs) {
    test::check(mine.size() == theirs.size(), what + ": as many times");
    for (std::size_t k = 0; k < mine.size() && k < theirs.size(); ++k) {
        oracle::check(what, mine[k], theirs[k]);
    }
}

void aux_drive(oracle::Random &rnd) {
    const Partition C(Interval(Tensor({0.0}), Tensor({4.0})), {4});
    const int64_t states = C.nr_of_cells() + 1;
    for (const int64_t m : {3, 9}) {
        std::vector<SparseMatrix> T, OT;
        Json ends = Json::array(), over = Json::array();
        for (int64_t u = 0; u < m; ++u) {
            T.push_back(aux_matrix(rnd, states));
            OT.push_back(aux_matrix(rnd, states));
            ends.push(wire(T.back().dense()));
            over.push(wire(OT.back().dense()));
        }
        // the chain of these inputs
        const MarkovChain chain(C, T, OT);
        // no limits, limits for all steps, limits and a free driver per step
        for (const int mode : {0, 1, 2}) {
            MarkovProblem problem;
            problem.initial_probability = aux_probability(rnd, states);
            problem.initial_inputs = aux_probability(rnd, m);
            problem.gamma = mode == 0 ? 0.2 : 1.7;
            problem.steps = 4;
            // the limits of the mode
            std::vector<Tensor> limits;
            limits.reserve(std::size_t(problem.steps));
            for (int64_t k = 0; k < (mode == 0 ? 0 : mode == 1 ? 1 : problem.steps); ++k) {
                limits.push_back(rnd.matrix(states, m).abs() * 0.3 + 0.05);
            }
            if (mode == 1) {
                problem.input_limits = limits.front();
            }
            if (mode == 2) {
                problem.input_limits = Tensor::stack(limits);
                problem.free_inputs = aux_probability(rnd, m);
            }
            const auto operands = [&](const char *key, const Json &value) {
                return lean::Operand{key, lean::Wire(value, oracle::dtype())};
            };
            // the same problem for the oracle
            std::vector<lean::Operand> request{
                {"states", states},
                operands("T", ends),
                operands("OT", over),
                oracle::number("gamma", problem.gamma),
                oracle::number("tiny", kBound),
                {"p0", lean::Tensor(problem.initial_probability.expand_dims(-1))},
                {"q0", lean::Tensor(problem.initial_inputs.expand_dims(-1))},
                {"steps", problem.steps}};
            if (problem.free_inputs) {
                request.push_back({"free", lean::Tensor(problem.free_inputs->expand_dims(-1))});
            }
            Json list = Json::array();
            // the limits one matrix after the other
            for (const Tensor &L : limits) {
                list.push(wire(L));
            }
            // without the field there is no limit
            if (mode != 0) {
                request.push_back(operands("limits", list));
            }
            const MarkovDistributions mine = chain.simulate(problem);
            const lean::Reply reply = lean::ask("markovChain.simulate", request);
            aux_same_times("simulate: at a point of time", mine.time_point,
                           reply.get<std::vector<lean::Tensor>>("timePoint"));
            aux_same_times("simulate: over a step", mine.time_interval,
                           reply.get<std::vector<lean::Tensor>>("timeInterval"));
        }
    }
}

void aux_marginal(oracle::Random &rnd) {
    const Partition C(Interval(Tensor({0.0, 0.0}), Tensor({3.0, 2.0})), {3, 4});
    const MarkovChain chain(C);
    const int64_t states = C.nr_of_cells() + 1, m = 9;
    const Tensor p = rnd.matrix(states, m).abs();
    for (const int64_t dim : {0, 1}) {
        const lean::Reply reply = lean::ask(
            "markovChain.marginal",
            {{"dividers", aux_dividers(C)}, {"inputs", m}, {"p", lean::Tensor(p)}, {"dim", dim}});
        oracle::check("marginal", chain.marginal(p, dim).expand_dims(-1),
                      reply.get<lean::Tensor>("value"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("markovChain.simulate")) {
        return test::finish("lean markov drive");
    }
    oracle::run("markovChain.simulate", aux_drive);
    oracle::run("markovChain.marginal", aux_marginal);
    return test::finish("lean markov drive");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
