// test_linear_sys_gradient_torch - gradients through the whole reachability computation, with
//
// autograd and with the hand-written backward pass of the matrix exponential, against central
// differences.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/backend/torch.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/linear_sys_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using test::lin::kAlgorithms;
using test::lin::name;

double max_diff(const torch::Tensor &a, const torch::Tensor &b) {
    return (a.to(torch::kCPU) - b.to(torch::kCPU)).abs().max().item<double>();
}

/// A scalar of the reachable tube: the support of every step's enclosure along `d`.
torch::Tensor loss(const torch::Tensor &A, const torch::Tensor &c, const torch::Tensor &G,
                   const std::string &algorithm, bool custom_backward, const torch::Tensor &d) {
    const Zonotope X0(from_torch(c, custom_backward), from_torch(G, custom_backward));
    const ReachSet<> r =
        LinearSys(from_torch(A, custom_backward))
            .reach({.initial_set = X0, .t_final = 1.0}, test::lin::algorithm(algorithm, 0.1, 6));
    const Tensor direction = from_torch(d, custom_backward);
    torch::Tensor total = torch::zeros({}, A.options());
    for (const Zonotope &Z : r.time_interval) {
        total = total + to_torch(Z.support_function(direction)).sum();
    }
    return total;
}

void gradients(const torch::TensorOptions &opts, const std::string &where) {
    const int64_t n = 3, m = 3;
    const torch::Tensor d = torch::randn({n}, opts);
    for (const std::string &algorithm : kAlgorithms) {
        const std::string what = where + ": " + name(algorithm);
        const torch::Tensor A0 = torch::randn({n, n}, opts) * 0.5;
        const torch::Tensor c0 = torch::randn({n}, opts), G0 = torch::randn({n, m}, opts);

        std::vector<torch::Tensor> grads[2];
        // the gradients of both implementations are compared
        for (const bool custom : {false, true}) {
            torch::Tensor A = A0.clone().requires_grad_(true), c = c0.clone().requires_grad_(true),
                          G = G0.clone().requires_grad_(true);
            grads[custom] = torch::autograd::grad({loss(A, c, G, algorithm, custom, d)}, {A, c, G});
        }
        for (int i = 0; i < 3; ++i) {
            check(max_diff(grads[0][i], grads[1][i]) < 1e-9,
                  what + ": the custom backward differs from autograd (input " + std::to_string(i) +
                      ")");
        }

        // Central differences over every entry of A, c and G.
        const double h = 1e-6;
        const torch::Tensor tensors[3] = {A0, c0, G0};
        double worst = 0.0;
        for (int which = 0; which < 3; ++which) {
            for (int64_t at = 0; at < tensors[which].numel(); ++at) {
                auto value = [&](double shift) {
                    torch::NoGradGuard no_grad;
                    torch::Tensor in[3] = {A0.clone(), c0.clone(), G0.clone()};
                    in[which].view({-1})[at] += shift;
                    // as in the run of the gradient: alg::Standard takes the recurrence with one
                    for (torch::Tensor &x : in) {
                        x.requires_grad_(true);
                    }
                    return loss(in[0], in[1], in[2], algorithm, false, d).item<double>();
                };
                const double want = (value(h) - value(-h)) / (2 * h);
                const double got = grads[0][which].to(torch::kCPU).view({-1})[at].item<double>();
                worst = std::max(worst, std::abs(want - got) / (1.0 + std::abs(want)));
            }
        }
        check(worst < 1e-5,
              what + ": a gradient is off from central differences by " + std::to_string(worst));
    }
}

/// The margin of a specification is differentiable too: how far the enclosure sits from the
/// wall, with respect to the system, moves the way a step in that direction says.
void the_margin_to_a_wall_has_a_gradient(const torch::TensorOptions &opts,
                                         const std::string &where) {
    const torch::Tensor A0 = torch::tensor({{-0.2, 1.0}, {-1.0, -0.2}}, opts);
    const Tensor wall_a = from_torch(torch::tensor({1.0, 0.0}, opts));
    const double wall_b = 2.0;
    auto margin = [&](const torch::Tensor &A) {
        const Zonotope X0(from_torch(torch::tensor({1.0, 0.5}, opts)),
                          from_torch(torch::tensor({{0.1, 0.0}, {0.0, 0.2}}, opts)));
        const ReachSet<> r = LinearSys(from_torch(A))
                                 .reach({.initial_set = X0, .t_final = 0.5},
                                        alg::Standard{.time_step = 0.1, .taylor_terms = 8});
        // Distance of the last enclosure to the wall x1 <= 2.
        return wall_b - to_torch(r.time_interval.back().support_function(wall_a)).sum();
    };
    torch::Tensor A = A0.clone().requires_grad_(true);
    const torch::Tensor g = torch::autograd::grad({margin(A)}, {A})[0];
    const double h = 1e-6;
    torch::Tensor up = A0.clone(), down = A0.clone();
    up[0][1] += h;
    down[0][1] -= h;
    // the recurrence, as in the run of the gradient
    up.requires_grad_(true);
    down.requires_grad_(true);
    torch::NoGradGuard no_grad;
    const double want = (margin(up).item<double>() - margin(down).item<double>()) / (2 * h);
    check(std::abs(g[0][1].item<double>() - want) < 1e-6, where + ": d margin / dA01");
    check(g.abs().sum().item<double>() > 0.0, where + ": the margin depends on A");
}

/// The proven steps of alg::Standard have no gradient and run on the CPU only: with a gradient or
/// on a GPU the recurrence runs.
void a_gradient_takes_the_recurrence(const torch::TensorOptions &opts, const std::string &where) {
    const torch::Tensor A = torch::tensor({{-0.2, 1.0}, {-1.0, -0.2}}, opts);
    const ReachProblem<> problem{
        .initial_set = Zonotope(from_torch(torch::tensor({1.0, 0.5}, opts)),
                                from_torch(torch::tensor({{0.1, 0.0}, {0.0, 0.2}}, opts))),
        .t_final = 0.5};
    const auto run = [&](const torch::Tensor &M) {
        return LinearSys(from_torch(M)).reach(problem, alg::Standard{.time_step = 0.1});
    };
    const auto R = run(A.clone().requires_grad_(true));
    check(R.time_interval.size() == 5 && R.time_interval[4].center().requires_grad(),
          where + ": a gradient through the recurrence");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    std::vector<torch::TensorOptions> all{torch::TensorOptions().dtype(torch::kDouble)};
    std::vector<std::string> names{"cpu"};
    if (torch::cuda::is_available()) {
        all.push_back(torch::TensorOptions().dtype(torch::kDouble).device(torch::kCUDA, 0));
        names.emplace_back("gpu");
    }
    const BackendScope torch_backend("torch");
    torch::manual_seed(7);
    for (std::size_t i = 0; i < all.size(); ++i) {
        gradients(all[i], names[i]);
        the_margin_to_a_wall_has_a_gradient(all[i], names[i]);
        a_gradient_takes_the_recurrence(all[i], names[i]);
    }
    return test::finish("linear_sys gradient");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
