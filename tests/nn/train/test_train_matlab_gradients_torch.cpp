// test_train_matlab_gradients_torch - MATLAB CORA's weight gradients of set-based training
//
// One step of nnSGDOptimizer(1, 0) changes the weights by minus their gradient, so MATLAB's train
// shows the gradient of its hand-written backward pass. For a network 2-4-2 with ReLUs, two points,
// noise 0.1, tau 0.5 and the cross-entropy: with every error in a generator (num_approx_err inf),
// and with held lines (exact_backprop false) also with num_approx_err 2, MATLAB's gradient is
// autograd's and the finite differences' (within single precision); with exact_backprop true and
// num_approx_err 2 it is not: the neurons without a generator keep their error's offset in the
// center, and the exact pass leaves out how that offset moves with the neuron's bounds. Its
// gradient then differs from the finite differences of its own loss by up to 3e-2 (a candidate
// error of CORA, docs/cora-differences.md); autograd, and the custom pass of this port, give the
// finite differences'.
//
// CORA: nn/@neuralNetwork/train.m
// CORA: nn/layers/nonlinear/@nnActivationLayer/backpropZonotopeBatch.m
// CORA authors: Lukas Koller
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#include "cora/nn/train/loss.h"
#include "train_testing.h"

#include <limits>

using namespace cora;
using test::check;
namespace tt = train_test;

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// MATLAB's gradient (gW1, gb1, gW2, gb2 flattened) for num_approx_err and exact_backprop.
struct Witness {
    double num_approx_err;
    bool exact;
    std::vector<double> gradient;
};

const std::vector<Witness> kMatlab = {
    // MATLAB's gradient, case 1: num_approx_err and exact_backprop as below
    {std::numeric_limits<double>::infinity(),
     true,
     {0.0573528409, -0.0859322697, -0.0468584932, 0.231491908,    -0.0334402695, -0.0159324165,
      0.37462005,   0.0461792126,  0.073121056,   -0.00167830137, 0.00533748837, 0.509609401,
      0.053819526,  -0.123182952,  0.0122280242,  0.0304815285,   -0.10491576,   0.190663636,
      0.0523835719, -0.0509566553, 0.00152574328, -0.00152572838}},
    // MATLAB's gradient, case 2: num_approx_err and exact_backprop as below
    {std::numeric_limits<double>::infinity(),
     false,
     {0.0479468703, -0.1087019,    -0.0468584932, 0.231491908,    -0.0639138594, -0.0574738756,
      0.0493306443, -0.0305525307, 0.0373704135,  -0.00167830137, -0.0746792182, 0.0629192665,
      0.053819526,  -0.123182952,  0.0122280242,  0.0304815285,   -0.10491576,   0.190663636,
      0.0523835719, -0.0509566553, 0.00152574328, -0.00152572838}},
    // MATLAB's gradient, case 3: num_approx_err and exact_backprop as below
    {2, true, {0.0574846566,  -0.0870199054, -0.0469540693, 0.233400866,  -0.0346415415,
               -0.0172550734, 0.360253543,   0.0518834963,  0.0732522309, -0.00167830137,
               0.00275403308, 0.500710368,   0.0541648455,  -0.124193311, 0.0113591077,
               0.0295587443,  -0.105653606,  0.192335129,   0.0523982495, -0.0461875089,
               0.00152574328, -0.00152572838}},
    // MATLAB's gradient, case 4: num_approx_err and exact_backprop as below
    {2, false, {0.0480358303,  -0.109864727,  -0.0469540693, 0.233400866,  -0.0640661493,
                -0.0575203672, 0.0494218692,  -0.031296812,  0.0373704135, -0.00167830137,
                -0.0746792182, 0.0629192665,  0.0541648455,  -0.124193311, 0.0113591077,
                0.0295587443,  -0.105653606,  0.192335129,   0.0523982495, -0.0461875089,
                0.00152574328, -0.00152572838}},
};

/// The weights' gradients of the set loss by autograd (custom: CORA's pass), flattened.
std::vector<double> aux_gradient(const Witness &w, bool custom, const torch::Tensor &x,
                                 const torch::Tensor &t, const std::string &device,
                                 bool finite_differences) {
    const auto D = torch::TensorOptions().dtype(torch::kDouble).device(torch::Device(device));
    const auto mat = [&](const std::vector<double> &v, int64_t r) {
        return torch::tensor(v, D).view({r, -1});
    };
    const std::vector<torch::Tensor> start = {mat({0.5, -0.3, 0.2, 0.8, -0.6, 0.4, 0.1, -0.9}, 4),
                                              torch::tensor({0.05, -0.1, 0.02, 0.1}, D),
                                              mat({0.3, -0.5, 0.7, 0.2, -0.4, 0.6, 0.1, -0.8}, 2),
                                              torch::tensor({0.1, -0.1}, D)};
    // the options of the run MATLAB made
    SetOptions o;
    o.objective = Objective::cross_entropy();
    o.perturbation.noise = 0.1;
    o.tau = 0.5;
    o.num_approx_err = w.num_approx_err;
    o.custom_backward = custom;
    o.exact_backprop = w.exact;
    const auto value = [&](const std::vector<torch::Tensor> &q) {
        const NeuralNetwork net(
            {{from_torch(q[0]), from_torch(q[1])}, {from_torch(q[2]), from_torch(q[3])}},
            {Activation::relu, Activation::identity});
        // the loss at the network of the parameters
        return to_torch((*make_loss(o))(net, from_torch(x), from_torch(t)).total);
    };
    std::vector<double> out;
    std::vector<torch::Tensor> p;
    for (const auto &e : start) p.push_back(e.clone().set_requires_grad(true));
    if (!finite_differences) value(p).backward();
    for (std::size_t k = 0; k < p.size(); ++k) {
        for (int64_t i = 0; i < p[k].numel(); ++i) {
            if (!finite_differences) {
                out.push_back(p[k].grad().reshape({-1})[i].item<double>());
                continue;
            }
            // the loss at the parameters moved by plus and minus h
            std::vector<torch::Tensor> a, b;
            for (const auto &e : start) {
                a.push_back(e.clone());
                b.push_back(e.clone());
            }
            a[k].view({-1})[i] += 1e-6;
            b[k].view({-1})[i] -= 1e-6;
            out.push_back((value(a).item<double>() - value(b).item<double>()) / 2e-6);
        }
    }
    return out;
}

double aux_gap(const std::vector<double> &a, const std::vector<double> &b) {
    double gap = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) gap = std::max(gap, std::abs(a[i] - b[i]));
    return gap;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    for (const std::string &device : tt::devices()) {
        const std::string at = " on " + device;
        const auto D = torch::TensorOptions().dtype(torch::kDouble).device(torch::Device(device));
        const torch::Tensor x = torch::tensor({0.3, 0.6, 0.7, 0.2}, D).view({2, 2});
        const torch::Tensor t = torch::tensor({1.0, 0.0, 0.0, 1.0}, D).view({2, 2});
        for (const Witness &w : kMatlab) {
            const std::string what = "num_approx_err " + std::to_string(w.num_approx_err) +
                                     (w.exact ? ", exact" : ", held");
            const std::vector<double> autograd = aux_gradient(w, false, x, t, device, false);
            const std::vector<double> custom = aux_gradient(w, true, x, t, device, false);
            const double to_matlab = aux_gap(custom, w.gradient);
            if (w.exact) {
                // autograd is the finite differences' gradient, and so is this port's pass
                const std::vector<double> fd = aux_gradient(w, false, x, t, device, true);
                check(aux_gap(autograd, fd) < 1e-6, "autograd = finite differences, " + what + at);
                check(aux_gap(custom, fd) < 1e-6, "custom pass = finite differences, " + what + at);
                std::cout << "  " << what << at
                          << ": MATLAB differs from the finite differences by "
                          << aux_gap(w.gradient, fd) << "\n";
                if (std::isinf(w.num_approx_err)) {
                    check(aux_gap(w.gradient, fd) < 1e-6,
                          "MATLAB = finite differences, " + what + at);
                } else {
                    // MATLAB's exact pass is not its loss's gradient (errors without generator)
                    check(aux_gap(w.gradient, fd) > 5e-3,
                          "MATLAB's exact pass differs from the finite differences, " + what + at);
                }
            } else {
                check(to_matlab < 1e-6, "custom pass with held lines = MATLAB's, " + what + at);
            }
        }
    }
    return test::finish("train gradients against MATLAB CORA (libtorch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
