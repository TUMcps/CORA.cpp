// test_linear_sys_dt_conform_torch - the gradient of the conformance cost, against differences
//
// The optimal cost of conform as a function of the parameters of the pedestrian model (gray box)
// and of the measurements, for both encodings of the containment, the "frob" cost, rotations and
// an outlier: the autograd gradient (the Lagrangian at the optimum) against central differences
// of the solved programs, in float64, on the CPU and on the GPU when there is one (the data drawn
// on the CPU, so both see the same); "frob" over twelve draws of the data. The general output
// matrices on the GPU equal those on the CPU.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow, Matthias Althoff
// CORA: contDynamics/@contDynamics/conform.m
// CORA: contDynamics/@linearSysDT/computeGO.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/backend/torch.h"
#include "testing.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The pedestrian model of the parameters p = (p1, p2, p3, p4) (CORA's loadDynamics).
LinearSysDT aux_pedestrian(const torch::Tensor &p) {
    const torch::Tensor z = torch::zeros({}, p.options());
    const auto row = [](const std::vector<torch::Tensor> &v) { return torch::stack(v); };
    const torch::Tensor A = torch::stack({row({p[0], z, p[1], z}), row({z, p[0], z, p[1]}),
                                          row({z, z, p[0], z}), row({z, z, z, p[0]})});
    const torch::Tensor B = torch::stack(
        {row({p[2], z, z, z}), row({z, p[2], z, z}), row({p[3], z, z, z}), row({z, p[3], z, z})});
    const torch::TensorOptions o = p.options().requires_grad(false);
    const torch::Tensor C = torch::tensor({{1.0, 0.0, 0.0, 0.0}, {0.0, 1.0, 0.0, 0.0}}, o);
    const torch::Tensor D = torch::tensor({{0.0, 0.0, 1.0, 0.0}, {0.0, 0.0, 0.0, 1.0}}, o);
    return LinearSysDT(from_torch(A), from_torch(B), std::nullopt, from_torch(C), from_torch(D),
                       std::nullopt, std::nullopt, std::nullopt, 0.01);
}

/// A suite of the true model and the estimate sets of CORA's tests, on the device of o.
struct Data {
    Trajectory suite;
    ReachProblem<> estimate;
};
/// The data of the seed: drawn on the CPU by a generator of its own, then moved to the device.
Data aux_data(const torch::TensorOptions &o, uint64_t seed) {
    at::Generator gen = at::make_generator<at::CPUGeneratorImpl>(seed);
    const torch::TensorOptions cpu = o.device(torch::kCPU);
    const torch::Tensor truth = torch::tensor({1.0, 0.01, 5e-5, 0.01}, o);
    const LinearSysDT sys = aux_pedestrian(truth);
    const int64_t M = 2, S = 3, K = 4;
    const torch::Tensor u = torch::randn({M, K, 4}, gen, cpu).to(o.device());
    const torch::Tensor x0 = 0.1 * torch::randn({M, 4}, gen, cpu).to(o.device());
    std::vector<torch::Tensor> ys;
    for (int64_t s = 0; s < S; ++s) {
        const torch::Tensor us =
            u + 0.2 * (2 * torch::rand({M, K, 4}, gen, cpu).to(o.device()) - 1);
        ys.push_back(to_torch(*sys.simulate(from_torch(x0), 0.03, from_torch(us)).y()).squeeze(1));
    }
    // the realizations side by side
    const Trajectory suite(from_torch(u), from_torch(x0.reshape({M, 1, 1, 4})),
                           from_torch(torch::stack(ys, 1)), {}, 0.01);
    ReachProblem<> P;
    const auto shape = [&](int64_t d) {
        return Zonotope(from_torch(torch::zeros({d}, o)),
                        from_torch(torch::cat({torch::eye(d, o), torch::ones({1, d}, o)})));
    };
    P.initial_set = shape(4);
    P.input_set = shape(4);
    return {suite, P};
}

/// The largest relative difference of the autograd gradient of f at x0 and central differences,
/// over the entries at_list.
template <class F>
/// Gradient error.
double aux_gradient_error(F f, const torch::Tensor &x0, double h,
                          const std::vector<int64_t> &at_list) {
    const torch::Tensor x = x0.clone().requires_grad_(true);
    const torch::Tensor grad = torch::autograd::grad({f(x)}, {x})[0].detach().cpu();
    double worst = 0;
    for (const int64_t at : at_list) {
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

/// The gradient of the options at the data of the seed is that of the optimum.
void aux_gradient_check(const torch::TensorOptions &o, const std::string &d, uint64_t seed,
                        const std::vector<std::pair<std::string, alg::ConformWhite>> &configs) {
    const Data data = aux_data(o, seed);
    const torch::Tensor p = torch::tensor({0.98, 0.012, 6e-5, 0.009}, o);
    for (const auto &[name, a] : configs) {
        const std::string what = d + " " + name + " (seed " + std::to_string(seed) + ")";
        // the parameters of the model: a gray-box loss
        const auto by_parameters = [&](const torch::Tensor &q) {
            return to_torch(aux_pedestrian(q).conform(data.suite, data.estimate, a).cost);
        };
        const double e1 = aux_gradient_error(by_parameters, p, 1e-7, {0, 1, 2, 3});
        check(e1 < 1e-4, what + ": the gradient by the parameters is off by " + std::to_string(e1));
        // the measurements
        const torch::Tensor y = to_torch(*data.suite.y());
        const auto by_data = [&](const torch::Tensor &q) {
            const Trajectory suite(data.suite.u(), data.suite.x(), from_torch(q), {}, 0.01);
            return to_torch(aux_pedestrian(p).conform(suite, data.estimate, a).cost);
        };
        const double e2 = aux_gradient_error(by_data, y, 1e-7, {0, 7, 18, 29, 47});
        check(e2 < 1e-4, what + ": the gradient by the data is off by " + std::to_string(e2));
    }
}

/// The gradient is that of the optimum: every option at one draw of the data, "frob" (a quadratic
/// program, solved exactly by active sets) at twelve.
void the_gradient_is_that_of_the_optimum(const torch::TensorOptions &o, const std::string &d) {
    aux_gradient_check(o, d, 3,
                       {{"gen", {.constraints = "gen"}},
                        {"half", {.constraints = "half"}},
                        {"rotations", {.constraints = "half", .num_rotations = 2}},
                        {"outlier", {.constraints = "gen", .num_outliers = 1}}});
    for (uint64_t seed = 1; seed <= 12; ++seed) {
        aux_gradient_check(o, d, seed, {{"frob", {.constraints = "half", .cost = "frob"}}});
    }
}

/// The go model on the device.
void the_go_model_on_the_device(const torch::TensorOptions &o, const std::string &d) {
    const LinearSysDT sys = aux_pedestrian(torch::tensor({1.0, 0.01, 5e-5, 0.01}, o));
    const GeneralOutputModel G = sys.general_output_model(6);
    check(G.D.device() == sys.A().device(), d + ": the general output model stays on the device");
    const LinearSysDT host = aux_pedestrian(
        torch::tensor({1.0, 0.01, 5e-5, 0.01}, torch::TensorOptions().dtype(torch::kDouble)));
    check(test::close(G.D.to("cpu"), host.general_output_model(6).D, 1e-14),
          d + ": the same on the CPU");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_device([](const torch::TensorOptions &o, const std::string &d) {
        the_gradient_is_that_of_the_optimum(o, d);
        the_go_model_on_the_device(o, d);
    });
    return test::finish("linearSysDT conform gradient");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
