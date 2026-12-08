// test_linear_sys_simulate_torch - linear_sys simulate over batches of systems and start points

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/backend/torch.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

double max_diff(const torch::Tensor &a, const torch::Tensor &b) {
    return (a.to(torch::kCPU) - b.to(torch::kCPU)).abs().max().item<double>();
}

/// The points of the trajectories per time point, shaped like the start points x0 (the leading
/// dimensions of a batch are flattened into the trajectories).
std::vector<Tensor> aux_points(const Trajectory &T, const torch::Tensor &x0) {
    std::vector<Tensor> points;
    for (const Tensor &p : T.points()) {
        points.push_back(p.reshape(Shape(x0.sizes().vec())));
    }
    return points;
}

/// Simulating from batched points under batched systems is one call and equals per-member calls.
void batched_simulate(const torch::TensorOptions &opts, const std::string &where) {
    const int64_t S = 3, n = 3, N = 6;
    const torch::Tensor As = torch::randn({S, n, n}, opts) * 0.5,
                        x0 = torch::randn({S, N, n}, opts);
    const std::vector<Tensor> all =
        aux_points(LinearSys(from_torch(As))
                       .simulate({.initial_state = from_torch(x0), .t_final = 1.0},
                                 alg::Exact{.time_step = 0.1}),
                   x0);
    check(all.size() == 11 && to_torch(all[3]).sizes().vec() == std::vector<int64_t>({S, N, n}),
          where + ": batched simulate shapes");
    // every member of the batch against its own run
    for (int64_t b = 0; b < S; ++b) {
        const std::vector<Tensor> one =
            aux_points(LinearSys(from_torch(As[b]))
                           .simulate({.initial_state = from_torch(x0[b]), .t_final = 1.0},
                                     alg::Exact{.time_step = 0.1}),
                       x0[b]);
        double worst = 0.0;
        for (std::size_t k = 0; k < all.size(); ++k) {
            worst = std::max(worst, max_diff(to_torch(all[k])[b], to_torch(one[k])));
        }
        check(worst < 1e-12, where + ": a batched trajectory differs from its own run, member " +
                                 std::to_string(b));
    }
    // One system, many start batches: the systems' identity broadcast keeps the shape.
    const std::vector<Tensor> shared =
        aux_points(LinearSys(from_torch(As[0]))
                       .simulate({.initial_state = from_torch(x0), .t_final = 0.5},
                                 alg::Exact{.time_step = 0.1}),
                   x0);
    check(to_torch(shared.back()).sizes().vec() == std::vector<int64_t>({S, N, n}),
          where + ": one system, batched starts");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_device([](const torch::TensorOptions &opts, const std::string &where) {
        batched_simulate(opts, where);
    });
    return test::finish("linear_sys simulate (libtorch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
