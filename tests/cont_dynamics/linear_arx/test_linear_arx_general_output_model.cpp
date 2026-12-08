// test_linear_arx_general_output_model - general_output_model: MATLAB CORA, superposition
//
// The general output matrices of CORA's example equal MATLAB CORA's; for random first outputs and
// inputs (fixed seed) C_k y0 + sum_j D_kj u(j) is the simulated output and A_k, B_k give the
// windows; the nominal outputs are those of simulate; wrong calls are refused, and the checks off
// do not change the model.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearARX/computeGO.m
// PROPERTY: contDynamics/@linearARX/computeGO.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/arx_testing.h"
#include "cont_dynamics/linear_arx/matlab_reference_arx.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Matches matlab cora.
void matches_matlab_cora(const std::string &b) {
    const GeneralOutputModel G = test::arx::linear().general_output_model(10);
    check(test::close(G.C, matlab_reference_arx::C_C, 1e-12), b + ": C of CORA");
    check(test::close(G.D, matlab_reference_arx::C_D, 1e-12), b + ": D of CORA");
}

/// The superposition of runs.
void superposition(const std::string &b) {
    const LinearARX sys = test::arx::linear();
    Rng rng(5);
    const int64_t K = 9;
    const Tensor y0 = Zonotope(Tensor::zeros({4}), Tensor::eye(4)).rand_point(1, rng);
    const Tensor u = Zonotope(Tensor::zeros({1}), Tensor::eye(1)).rand_point(K, rng);
    const GeneralOutputModel G =
        sys.general_output_model(K, y0.reshape(Shape{1, 2, 2}), u.reshape(Shape{1, K, 1}));
    const Tensor y =
        sys.simulate(y0.reshape(Shape{2, 2}), double(K - 1) * 0.1, u).y()->reshape(Shape{K, 2});
    // y(k) = C_k y0 + sum_j D_kj u(j), all k at once
    const Tensor by_go = G.C.matmul(y0.reshape(Shape{4, 1})).squeeze(2) +
                         G.D.matmul(u.reshape(Shape{1, K, 1, 1})).squeeze(3).sum(1);
    check(test::close(by_go, y, 1e-12), b + ": C y0 + D u is the run");
    check(test::close(G.y->squeeze(0), y, 0), b + ": the nominal run");
    // the window of time point k: the outputs k-1, k
    const int64_t k = 6;
    const Tensor window =
        G.A.slice(0, k, k + 1).squeeze(0).matmul(y0.reshape(Shape{4, 1})).squeeze(1) +
        G.B.slice(0, k, k + 1).squeeze(0).matmul(u.reshape(Shape{K, 1, 1})).squeeze(2).sum(0);
    check(test::close(window, y.slice(0, k - 1, k + 1).reshape(Shape{4}), 1e-12),
          b + ": A and B give the window");
}

/// Wrong calls are refused.
void wrong_calls_are_refused(const std::string &b) {
    const LinearARX sys = test::arx::linear();
    check(test::raises([&] { sys.general_output_model(1); }, Error::wrong_value),
          b + ": fewer time points than the order");
    const Tensor on = sys.general_output_model(8).D;
    ChecksScope off(false);
    check(test::close(sys.general_output_model(8).D, on, 0), b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        matches_matlab_cora(b);
        superposition(b);
        wrong_calls_are_refused(b);
    });
    return test::finish("linearARX computeGO");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
