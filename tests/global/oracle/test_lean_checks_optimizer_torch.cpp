// test_lean_checks_optimizer_torch - the steps of SGD and Adam that CORALean checks
//
// CORA.cpp's optimizers are libtorch's SGD and Adam as make_optimizer builds them from the
// options; the oracle checks every step's parameters and moments against the step over the
// rationals, so that a wrong option of the built optimizer is refused too.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: nn/optim/nnOptimizer.m:step [checked]
// ORACLE: nn/optim/nnOptimizer.m:nnOptimizer [checked]
// ORACLE: nn/optim/nnSGDOptimizer.m:nnSGDOptimizer [checked]
// ORACLE: nn/optim/nnAdamOptimizer.m:nnAdamOptimizer [checked]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "check_testing.h"
#include "cora/global/json.h"
#include "cora/global/oracle/scalars.h"
#include "cora/nn/train/optimizer.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "oracle_testing.h"
#include "testing.h"

#include <torch/torch.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
namespace oracle = test::oracle;
using namespace test::oracle::check_answer;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The entries of a tensor.
std::vector<double> aux_data(const torch::Tensor &t) {
    const torch::Tensor c = t.detach().contiguous().to(torch::kCPU, torch::kFloat64);
    const double *p = c.data_ptr<double>();
    return {p, p + c.numel()};
}

/// A list of one number.
Json aux_one(double x) { return lean::wire_scalars({x}); }

/// g + lambda w.
std::vector<double> aux_decayed(const std::vector<double> &g, const std::vector<double> &w,
                                double lambda) {
    std::vector<double> d(g.size());
    for (std::size_t i = 0; i < g.size(); ++i) {
        d[i] = g[i] + lambda * w[i];
    }
    return d;
}

/// The step of SGD the request of checkSgdStep holds.
void aux_sgd(oracle::Random &rnd) {
    for (const auto &[mu, lambda] : {std::pair{0.0, 0.0}, {0.9, 0.0}, {0.5, 0.1}, {0.0, 0.2}}) {
        const OptimizerOptions options = OptimizerOptions::sgd(0.05, mu, lambda);
        torch::Tensor p = torch::tensor(rnd.point(6).data(), torch::kFloat64).requires_grad_(true);
        const auto optimizer = make_optimizer({p}, options);
        std::vector<double> m(6, 0.0);
        for (int step = 0; step < 3; ++step) {
            const std::vector<double> w = aux_data(p), g = rnd.point(6).data();
            p.mutable_grad() = torch::tensor(g, torch::kFloat64);
            optimizer->step();
            const std::vector<double> w2 = aux_data(p);
            // without momentum torch keeps no buffer
            const std::vector<double> m2 =
                mu == 0.0 ? aux_decayed(g, w, lambda)
                          : aux_data(static_cast<torch::optim::SGDParamState &>(
                                         *optimizer->state().at(p.unsafeGetTensorImpl()))
                                         .momentum_buffer());
            // the request with the claimed parameters
            const auto ask = [&](const std::vector<double> &next, double lr) {
                return Json::object()
                    .set("n", Json(6))
                    .set("tol", aux_one(1e-12))
                    .set("lr", aux_one(lr))
                    .set("mu", aux_one(mu))
                    .set("lambda", aux_one(lambda))
                    .set("w", vec(w))
                    .set("g", vec(g))
                    .set("m", vec(m))
                    .set("w2", vec(next))
                    .set("m2", vec(m2));
            };
            // the step, and wrong ones
            yes("SGD", "neuralNetwork.checkSgdStep", ask(w2, options.lr));
            no("another learning rate", "neuralNetwork.checkSgdStep", ask(w2, 1.01 * options.lr));
            no("no step", "neuralNetwork.checkSgdStep", ask(w, options.lr));
            m = m2;
        }
    }
}

void aux_adam(oracle::Random &rnd) {
    // plain, with weight decay and AMSGrad
    for (const auto &[lambda, amsgrad] : {std::pair{0.0, false}, {0.1, false}, {0.0, true}}) {
        const OptimizerOptions options =
            OptimizerOptions::adam(0.01, 0.9, 0.99, 1e-8, lambda, amsgrad);
        torch::Tensor p = torch::tensor(rnd.point(6).data(), torch::kFloat64).requires_grad_(true);
        const auto optimizer = make_optimizer({p}, options);
        std::vector<double> m(6, 0.0), v(6, 0.0), vmax(6, 0.0);
        // three steps, the moments carried along
        for (int t = 1; t <= 3; ++t) {
            const std::vector<double> w = aux_data(p), g = rnd.point(6).data();
            p.mutable_grad() = torch::tensor(g, torch::kFloat64);
            optimizer->step();
            const std::vector<double> w2 = aux_data(p);
            auto &state = static_cast<torch::optim::AdamParamState &>(
                *optimizer->state().at(p.unsafeGetTensorImpl()));
            const std::vector<double> m2 = aux_data(state.exp_avg()),
                                      v2 = aux_data(state.exp_avg_sq()),
                                      top = amsgrad ? aux_data(state.max_exp_avg_sq()) : v2;
            // bounds of the root of the corrected second moment
            std::vector<double> lo, hi;
            for (const double x : top) {
                const double s = std::sqrt(x / (1 - std::pow(options.beta2, t)));
                lo.push_back(s * (1 - 1e-12));
                hi.push_back(s * (1 + 1e-12));
            }
            // the request with the claimed parameters
            const auto ask = [&](const std::vector<double> &next, double beta1) {
                return Json::object()
                    .set("n", Json(6))
                    .set("tol", aux_one(1e-10))
                    .set("lr", aux_one(options.lr))
                    .set("beta1", aux_one(beta1))
                    .set("beta2", aux_one(options.beta2))
                    // epsilon, decay, step and the values before and after
                    .set("epsilon", aux_one(options.epsilon))
                    .set("lambda", aux_one(lambda))
                    .set("t", Json(t))
                    .set("amsgrad", Json(int(amsgrad)))
                    .set("w", vec(w))
                    .set("g", vec(g))
                    .set("m", vec(m))
                    .set("v", vec(v))
                    .set("vmax", vec(vmax))
                    .set("w2", vec(next))
                    .set("m2", vec(m2))
                    .set("v2", vec(v2))
                    .set("vmax2", vec(top))
                    .set("lo", vec(lo))
                    .set("hi", vec(hi));
            };
            // the step, and wrong ones
            yes("Adam", "neuralNetwork.checkAdamStep", ask(w2, options.beta1));
            no("another decay", "neuralNetwork.checkAdamStep", ask(w2, 0.8));
            no("no step", "neuralNetwork.checkAdamStep", ask(w, options.beta1));
            m = m2;
            v = v2;
            vmax = top;
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("neuralNetwork.checkSgdStep")) {
        return test::finish("lean checks optimizer");
    }
    // the fixed seed of this test
    oracle::Random rnd(40000);
    aux_sgd(rnd);
    aux_adam(rnd);
    return test::finish("lean checks optimizer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
