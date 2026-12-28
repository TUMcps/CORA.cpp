// traffic_fixtures - the chain and the vehicles of the MATLAB reference of the traffic modes
//
// The same rules as the MATLAB script that computed the reference numbers.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the fixtures of the tests of the traffic modes.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <utility>
#include <vector>

namespace test {

/// The chain of the MATLAB reference: from state j the share (u + 1) / (m + 2) moves on to the
/// next state, over the step half of it; the outside and the last state hold.
inline cora::dynamics::MarkovChain traffic_chain(int64_t m) {
    const cora::dynamics::Partition field(cora::Tensor({{0.0, 100.0}, {0.0, 20.0}}), {10, 2});
    const std::size_t n = std::size_t(field.nr_of_cells()) + 1;
    std::vector<cora::SparseMatrix> T, OT;
    for (int64_t u = 0; u < m; ++u) {
        std::vector<double> end(n * n, 0.0), over(n * n, 0.0);
        const double a = double(u + 1) / double(m + 2);
        for (std::size_t j = 0; j < n; ++j) {
            const std::size_t next = j == 0 || j + 1 == n ? j : j + 1;
            end[j * n + j] += 1 - a;
            end[next * n + j] += a;
            over[j * n + j] += 1 - a / 2;
            over[next * n + j] += a / 2;
        }
        const cora::Shape shape{int64_t(n), int64_t(n)};
        T.push_back(cora::SparseMatrix::from_dense(cora::Tensor::from_data(end, shape)));
        OT.push_back(cora::SparseMatrix::from_dense(cora::Tensor::from_data(over, shape)));
    }
    return {field, T, OT};
}

/// The interaction matrix of the reference, of N = 20 cells and m inputs.
inline cora::Tensor traffic_interaction(int64_t m) {
    const int64_t n = 21;
    std::vector<double> theta;
    for (int64_t r = 0; r < n * m; ++r) {
        for (int64_t c = 0; c < n * m; ++c) {
            const int64_t k = (r / m) * 7 + (r % m) * 3 + (c / m) * 5 + c % m;
            theta.push_back(double(1 + k % 11) / double(8 * n));
        }
    }
    return cora::Tensor::from_data(theta, {n * m, n * m});
}

/// The start of the reference: half on the states 1 and 6, inputs uniform, the free driver by
/// their number.
inline cora::dynamics::MarkovProblem traffic_problem(int64_t m, int64_t steps) {
    std::vector<double> p(21, 0.0), free;
    p[1] = p[6] = 0.5;
    for (int64_t u = 0; u < m; ++u) {
        free.push_back(2.0 * double(u + 1) / double(m * (m + 1)));
    }
    return {.initial_probability = cora::Tensor::from_data(p, {21}),
            .initial_inputs =
                cora::Tensor::from_data(std::vector<double>(std::size_t(m), 1.0 / double(m)), {m}),
            .free_inputs = cora::Tensor::from_data(free, {m}),
            .steps = steps};
}

/// The pairs (21, m) with the whole probability at one pair of state and input.
inline cora::Tensor at_pair(int64_t m, std::initializer_list<std::pair<int64_t, double>> pairs) {
    std::vector<double> p(std::size_t(21 * m), 0.0);
    for (const auto &[index, share] : pairs) {
        p[std::size_t(index)] = share;
    }
    return cora::Tensor::from_data(p, {21, m});
}

/// The sum of p (N + 1, m) weighted by the number of each pair from 1.
inline double ramp(const cora::Tensor &p) {
    const std::vector<double> v = p.data();
    double sum = 0;
    for (std::size_t k = 0; k < v.size(); ++k) {
        sum += double(k + 1) * v[k];
    }
    return sum;
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
