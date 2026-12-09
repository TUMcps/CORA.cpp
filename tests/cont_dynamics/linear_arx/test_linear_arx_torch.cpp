// test_linear_arx_torch - gradients of the ARX models and of the fits, against differences
//
// In float64 on the CPU and on the GPU when there is one: the autograd gradients of the size of
// the reachable output sets and of the simulation error of a linear ARX model by its matrices, of
// the ARX model of a state-space system by A, and of a run of a nonlinear ARX model by its first
// outputs, against central differences; the gradient of the simulation error vanishes at the
// fit of "opt" (its Jacobian is that of the runs); identify and the general output model on the
// device equal those on the CPU.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow, Niklas Kochdumper
// CORA: contDynamics/@linearARX/reach.m
// CORA: contDynamics/@linearARX/simulate.m
// CORA: contDynamics/@linearARX/identify.m
// CORA: contDynamics/@linearARX/computeGO.m
// CORA: contDynamics/@linearSysDT/linearARX.m
// CORA: contDynamics/@nonlinearARX/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/global/backend/torch.h"
#include "cora/global/expr.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The largest relative difference of the autograd gradient of f at x0 and central differences.
template <class F>
double aux_gradient_error(F f, const torch::Tensor &x0, double h) {
    const torch::Tensor x = x0.clone().requires_grad_(true);
    const torch::Tensor grad = torch::autograd::grad({f(x)}, {x})[0].detach().cpu();
    double worst = 0;
    for (int64_t at = 0; at < x0.numel(); ++at) {
        const auto value = [&](double shift) {
            torch::NoGradGuard no_grad;
            torch::Tensor y = x0.clone();
            y.view({-1})[at] += shift;
            return f(y).template item<double>();
        };
        const double want = (value(h) - value(-h)) / (2 * h);
        const double got = grad.reshape({-1})[at].item<double>();
        worst = std::max(worst, std::abs(want - got) / (1.0 + std::abs(want)));
    }
    return worst;
}

/// CORA's example with the matrices on the device of o.
struct Example {
    torch::Tensor A, B, u, y0;
};
Example aux_example(const torch::TensorOptions &o) {
    return {torch::tensor({-0.4, 0.6, 0.6, -0.4, 0.1, 0.0, 0.2, -0.5}, o).reshape({2, 2, 2}),
            torch::tensor({0.0, 0.0, 0.3, -0.7, 0.1, 0.0}, o).reshape({3, 2, 1}),
            torch::linspace(-0.5, 0.5, 10, o).reshape({10, 1}),
            torch::tensor({1.0, 2.0, -1.0, 0.5}, o)};
}

/// The gradients of reach and simulate.
void gradients_of_reach_and_simulate(const torch::TensorOptions &o, const std::string &d) {
    const Example e = aux_example(o);
    // the sum over the time points of the radii of the intervals of the output sets
    const auto size = [&](const torch::Tensor &A, const torch::Tensor &B) {
        const LinearARX sys(from_torch(A), from_torch(B), 0.1);
        const ReachProblem<> P{
            .initial_set = Zonotope(from_torch(e.y0), from_torch(0.1 * torch::eye(4, o))),
            .input_set =
                Zonotope(from_torch(torch::zeros({1}, o)), from_torch(torch::ones({1, 1}, o))),
            .t_final = 0.9,
            .input = from_torch(e.u)};
        torch::Tensor total = torch::zeros({}, o);
        for (const Zonotope &Y : sys.reach(P).time_point) {
            total = total + to_torch(Y.generators()).abs().sum();
        }
        return total;
    };
    // by the output matrices, then by the input matrices
    check(aux_gradient_error([&](const torch::Tensor &A) { return size(A, e.B); }, e.A, 1e-6) <
              1e-6,
          d + ": reach by A_bar");
    check(aux_gradient_error([&](const torch::Tensor &B) { return size(e.A, B); }, e.B, 1e-6) <
              1e-6,
          d + ": reach by B_bar");
    // the squared outputs of a run
    const auto run = [&](const torch::Tensor &A) {
        const LinearARX sys(from_torch(A), from_torch(e.B), 0.1);
        return to_torch(*sys.simulate(from_torch(e.y0), 0.9, from_torch(e.u)).y()).square().sum();
    };
    check(aux_gradient_error(run, e.A, 1e-6) < 1e-6, d + ": simulate by A_bar");
}

/// The fit is a stationary point.
void the_fit_is_stationary(const torch::TensorOptions &o, const std::string &d) {
    const Example e = aux_example(o);
    const LinearARX truth(from_torch(e.A), from_torch(e.B), 0.1);
    torch::manual_seed(5);
    const torch::Tensor y0 = torch::randn({4, 2, 2}, o), u = torch::randn({4, 30, 1}, o);
    const torch::Tensor y = to_torch(*truth.simulate(from_torch(y0), 2.9, from_torch(u)).y()) +
                            0.05 * torch::randn({4, 1, 30, 2}, o);
    // noisy runs of the truth
    const Trajectory T(from_torch(u), std::nullopt, from_torch(y), {}, 0.1);
    const auto gradient = [&](const LinearARX &fit) {
        const torch::Tensor A = to_torch(fit.A_bar()).detach().clone().requires_grad_(true);
        const torch::Tensor B = to_torch(fit.B_bar()).detach().clone().requires_grad_(true);
        const LinearARX sys(from_torch(A), from_torch(B), 0.1);
        const torch::Tensor sim = to_torch(
            *sys.simulate(from_torch(y.squeeze(1).slice(1, 0, 2)), 2.9, from_torch(u)).y());
        const auto g = torch::autograd::grad({(sim - y).square().sum()}, {A, B});
        return std::sqrt(g[0].square().sum().item<double>() + g[1].square().sum().item<double>());
    };
    // the gradient at the fit of opt, relative to the one at dmd
    const LinearARX dmd = LinearARX::identify(T, alg::Dmd{}, 2);
    const LinearARX fit = LinearARX::identify(T, alg::SimulationFit{}, 2);
    check(gradient(fit) < 1e-6 * std::max(1.0, gradient(dmd)),
          d + ": the gradient vanishes at opt");
    check(fit.A_bar().device() == from_torch(e.A).device(), d + ": the fit stays on the device");
}

/// The gradient of the conversion and of a nonlinear run.
void gradients_of_conversion_and_nonlinear(const torch::TensorOptions &o, const std::string &d) {
    const torch::Tensor A0 = torch::tensor({0.9, 0.1, -0.2, 0.8}, o).reshape({2, 2});
    const auto arx = [&](const torch::Tensor &A) {
        const LinearSysDT sys(
            from_torch(A), from_torch(torch::tensor({0.0, 1.0}, o).reshape({2, 1})), std::nullopt,
            from_torch(torch::tensor({1.0, 0.0}, o).reshape({1, 2})), std::nullopt, std::nullopt,
            std::nullopt, std::nullopt, 0.1);
        const LinearARX m = sys.linear_arx();
        return to_torch(m.A_bar()).sum() + to_torch(m.B_bar()).square().sum();
    };
    check(aux_gradient_error(arx, A0, 1e-6) < 1e-6, d + ": linear_arx by A");
    // a run of a nonlinear model by its first outputs
    const NonlinearARX nl(
        [](const std::vector<Expr> &y, const std::vector<Expr> &u) {
            return std::vector<Expr>{0.5 * y[1] + 0.1 * sin(y[0]) + u[2]};
        },
        1, 1, 2, 0.1);
    const torch::Tensor u = torch::linspace(-1, 1, 8, o).reshape({8, 1});
    const auto run = [&](const torch::Tensor &y0) {
        return to_torch(*nl.simulate(from_torch(y0), 0.7, from_torch(u)).y()).square().sum();
    };
    check(aux_gradient_error(run, torch::tensor({0.3, -0.4}, o).reshape({2, 1}), 1e-6) < 1e-6,
          d + ": a nonlinear run by y0");
}

/// The go model on the device.
void the_go_model_on_the_device(const torch::TensorOptions &o, const std::string &d) {
    const Example e = aux_example(o);
    const GeneralOutputModel G =
        LinearARX(from_torch(e.A), from_torch(e.B), 0.1).general_output_model(8);
    const Example h = aux_example(torch::TensorOptions().dtype(torch::kDouble));
    const GeneralOutputModel H =
        LinearARX(from_torch(h.A), from_torch(h.B), 0.1).general_output_model(8);
    check(test::close(G.D.to("cpu"), H.D, 1e-14) && test::close(G.C.to("cpu"), H.C, 1e-14),
          d + ": the same on the CPU");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_device([](const torch::TensorOptions &o, const std::string &d) {
        gradients_of_reach_and_simulate(o, d);
        the_fit_is_stationary(o, d);
        gradients_of_conversion_and_nonlinear(o, d);
        the_go_model_on_the_device(o, d);
    });
    return test::finish("ARX gradients");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
