// priv_runs - the runs of a trajectory object, one by one
//
// The object pads a run that ended before the others with NaN (a hybrid automaton without a
// transition); these samples are no points of the run.
//
// Syntax:
//           std::vector<Run> runs = priv_runs(x, times);
//
// Inputs:
//           x - the values (M, S, K, n) of the M trajectories with S realizations each
//           times - the times of the samples, K or more
//
// Outputs:
//           runs - the M S runs, the realizations of the first trajectory first
//
// See also: Specification::check, first_violation, robustness

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: Trajectory keeps its runs in one array, CORA a list of objects

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "specification/private/priv_runs.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of samples of the run at `row` (K, n) before its end.
int64_t aux_length(const double *row, int64_t K, int64_t n) {
    int64_t length = K;
    while (length > 0 && std::all_of(row + (length - 1) * n, row + length * n,
                                     [](double x) { return std::isnan(x); })) {
        --length;
    }
    return length;
}

/// The run whose values start at `row`.
Run aux_run(const Tensor &x, const std::vector<double> &times, const double *row) {
    const int64_t n = x.size(3), length = aux_length(row, x.size(2), n);
    return {Tensor::like(x, std::vector<double>(row, row + length * n), {length, n}),
            std::vector<double>(times.begin(), times.begin() + length)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Run> priv_runs(const Tensor &x, const std::vector<double> &times) {
    // 1. the sizes and the values
    const int64_t N = x.size(0) * x.size(1), K = x.size(2), n = x.size(3);
    const std::vector<double> data = x.data();
    // 2. the runs
    std::vector<Run> runs;
    runs.reserve(N);
    // 3. the samples of each before its end
    for (int64_t r = 0; r < N; ++r) {
        runs.push_back(aux_run(x, times, data.data() + r * K * n));
    }
    // 4. in order
    return runs;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
