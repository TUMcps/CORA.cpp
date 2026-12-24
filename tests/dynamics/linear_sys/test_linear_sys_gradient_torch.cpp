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
#include <utility>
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
    torch::NoGradGuard no_grad;
    const double want = (margin(up).item<double>() - margin(down).item<double>()) / (2 * h);
    check(std::abs(g[0][1].item<double>() - want) < 1e-6, where + ": d margin / dA01");
    check(g.abs().sum().item<double>() > 0.0, where + ": the margin depends on A");
}

/// A system with an input set: A, B, the initial set c, G and the input set u, M, all of which
/// have a gradient. The entries of the sets stay away from zero, where a magnitude has a kink.
struct WithInput {
    std::vector<torch::Tensor> parts;

    /// The members of a batch along the first axis of all but B, or one system.
    static WithInput draw(const torch::TensorOptions &opts, bool batch) {
        auto part = [&](const std::vector<int64_t> &shape, double scale) {
            const torch::Tensor x = torch::randn(shape, opts) * scale;
            return x + 0.2 * scale * x.sign();
        };
        auto some = [&](std::vector<int64_t> shape) {
            if (batch) {
                shape.insert(shape.begin(), 2);
            }
            return shape;
        };
        return {{part(some({3, 3}), 0.4), part({3, 2}, 0.5), part(some({3}), 1.0),
                 part(some({2, 3}), 0.1), part(some({2}), 0.2), part(some({2, 2}), 0.1)}};
    }

    /// The reachable sets for these parts.
    static ReachSet<> run(const std::vector<torch::Tensor> &x, bool custom, int order) {
        auto in = [custom](const torch::Tensor &t) { return from_torch(t, custom); };
        ReachProblem<> p;
        p.initial_set = Zonotope(in(x[2]), in(x[3]));
        p.input_set = Zonotope(in(x[4]), in(x[5]));
        p.t_final = 0.5;
        return LinearSys(in(x[0]), in(x[1]))
            .reach(p, alg::Standard{.time_step = 0.1, .zonotope_order = order});
    }

    /// The support of the sets over the steps and at their ends along d, summed.
    static torch::Tensor loss(const std::vector<torch::Tensor> &x, bool custom, int order,
                              const torch::Tensor &d) {
        const ReachSet<> R = run(x, custom, order);
        const Tensor direction = from_torch(d, custom);
        torch::Tensor total = torch::zeros({}, d.options());
        for (const Zonotope &Z : R.time_interval) {
            total = total + to_torch(Z.support_function(direction)).sum();
        }
        for (const Zonotope &Z : R.time_point) {
            total = total + to_torch(Z.support_function(direction)).sum();
        }
        return total;
    }
};

/// With an input set: the gradients of every part against central differences, and the custom
/// backward pass of e^{A dt} against autograd through its series; without a reduction and with one,
/// for one system and for a batch.
void gradients_with_an_input(const torch::TensorOptions &opts, const std::string &where) {
    const torch::Tensor d = torch::tensor({0.7, -0.4, 0.5}, opts);
    // the last: a step that needs substeps, ||A|| dt = 40, in a batch only for one member
    for (const auto &[order, stiff] : {std::pair{50, 0.0}, {2, 0.0}, {3, 400.0}}) {
        for (const bool batch : {false, true}) {
            const std::string what = where + ", input, order " + std::to_string(order) +
                                     (stiff > 0 ? ", substeps" : "") +
                                     (batch ? ", batch" : ", one system");
            std::vector<torch::Tensor> at = WithInput::draw(opts, batch).parts;
            const torch::Tensor damping = torch::eye(3, opts) * stiff;
            at[0] = batch ? torch::stack({at[0][0], at[0][1] - damping}) : at[0] - damping;
            std::vector<torch::Tensor> grads[2];
            // through the series by autograd, then by the custom backward pass
            for (const bool custom : {false, true}) {
                std::vector<torch::Tensor> x;
                x.reserve(at.size());
                for (const torch::Tensor &t : at) {
                    x.push_back(t.clone().requires_grad_(true));
                }
                grads[custom] = torch::autograd::grad({WithInput::loss(x, custom, order, d)}, x);
            }
            const double h = 1e-6;
            for (std::size_t which = 0; which < at.size(); ++which) {
                const std::string part = what + ", part " + std::to_string(which);
                check(max_diff(grads[0][which], grads[1][which]) < 1e-9,
                      part + ": the custom backward is that of autograd");
                check(grads[0][which].abs().sum().item<double>() > 0, part + ": has a gradient");
                // central differences over every entry
                double worst = 0.0;
                for (int64_t e = 0; e < at[which].numel(); ++e) {
                    auto value = [&](double shift) {
                        std::vector<torch::Tensor> x = at;
                        x[which] = at[which].clone();
                        x[which].view({-1})[e] += shift;
                        return WithInput::loss(x, false, order, d).item<double>();
                    };
                    const double want = (value(h) - value(-h)) / (2 * h);
                    const double got = grads[0][which].reshape({-1})[e].item<double>();
                    worst = std::max(worst, std::abs(want - got) / (1.0 + std::abs(want)));
                }
                check(worst < 1e-6,
                      part + ": off from central differences by " + std::to_string(worst));
            }
        }
    }
}

/// A member whose powers overflow, so that it takes substeps, leaves the gradient of the others and
/// has one itself.
void an_overflow_keeps_the_gradient(const torch::TensorOptions &opts, const std::string &where) {
    const torch::Tensor mild = torch::tensor({{-0.5, 1.0}, {-1.0, -0.5}}, opts),
                        wild = torch::eye(2, opts) * -1e6;
    auto gradient = [&](const std::vector<torch::Tensor> &systems) {
        const torch::Tensor A = torch::stack(systems).requires_grad_(true);
        const Zonotope X0(from_torch(torch::tensor({1.0, 0.5}, opts)),
                          from_torch(torch::eye(2, opts) * 0.1));
        const ReachSet<> R =
            LinearSys(from_torch(A))
                .reach({.initial_set = X0, .t_final = 0.002}, alg::Standard{.time_step = 0.001});
        const Tensor d = from_torch(torch::tensor({0.7, -0.4}, opts));
        torch::Tensor total = torch::zeros({}, opts);
        for (const Zonotope &Z : R.time_interval) {
            total = total + to_torch(Z.support_function(d)).sum();
        }
        return torch::autograd::grad({total}, {A})[0];
    };
    const torch::Tensor both = gradient({mild, wild}), one = gradient({mild});
    check(both.isfinite().all().item<bool>(), where + ": every gradient is finite");
    check(max_diff(both[0], one[0]) < 1e-12, where + ": the gradient of the other member");
}

/// A gradient changes neither the steps nor the sets.
void a_gradient_keeps_the_proven_steps(const torch::TensorOptions &opts, const std::string &where) {
    std::vector<torch::Tensor> x = WithInput::draw(opts, false).parts;
    const ReachSet<> without = WithInput::run(x, false, 2);
    x[0] = x[0].clone().requires_grad_(true);
    const ReachSet<> with = WithInput::run(x, false, 2);
    check(with.proven && without.proven && with.time_interval[4].center().requires_grad(),
          where + ": proven with a gradient");
    for (std::size_t k = 0; k < 5; ++k) {
        const Zonotope &a = with.time_interval[k], &b = without.time_interval[k];
        check(max_diff(to_torch(a.center()), to_torch(b.center())) < 1e-13 &&
                  max_diff(to_torch(a.generators()), to_torch(b.generators())) < 1e-13,
              where + ": the same sets with a gradient");
    }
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
        gradients_with_an_input(all[i], names[i]);
        an_overflow_keeps_the_gradient(all[i], names[i]);
        a_gradient_keeps_the_proven_steps(all[i], names[i]);
    }
    return test::finish("linear_sys gradient");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
