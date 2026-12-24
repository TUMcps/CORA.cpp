// test_polytope_contains_points_torch - the flags of a cloud whatever torch is set to
//
// The settings of torch that change its arithmetic do not change the flags: autocast, which
// multiplies single precision in half, and subnormal numbers flushed to zero.

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA decides in floating point, up to a tolerance

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cloud_testing.h"
#include "cora/global/backend/torch.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "polytope_testing.h"
#include "sets/polytope/private/priv.h"
#include "testing.h"

#include <ATen/autocast_mode.h>
#include <string>
#include <torch/torch.h>
#include <vector>

using namespace cora;
using namespace cora::sets;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A cloud in single precision while autocast is on.
void aux_autocast(bool cuda) {
    Rng rng(3);
    const Polytope P = test::random_polytope(rng, 5, 10);
    const auto C = test::halfspaces(P.A().to(DType::float32), P.b().to(DType::float32));
    const Tensor X = test::cloud_near(rng, C, 600);
    const Tensor grad = from_torch(to_torch(X).detach().clone().requires_grad_());
    const auto device = cuda ? at::kCUDA : at::kCPU;
    at::autocast::set_autocast_enabled(device, true);
    const bool half = to_torch(C.A.matmul(X.matrix_transpose())).scalar_type() != torch::kFloat;
    test::check_cloud(C, X, "autocast");
    test::check_cloud(C, grad, "autocast with a gradient");
    at::autocast::clear_cache();
    at::autocast::set_autocast_enabled(device, false);
    test::check(half, "autocast was on");
}

/// Entries that are flushed to zero while their products are not small: 1e-310 x <= b, x = 1e300.
void aux_flush() {
    const auto C = test::halfspaces(Tensor({{1e-310, 0.0}, {0.0, 1.0}}),
                                    Tensor::from_data({0.5e-10, 1.0}, {2}));
    const Tensor large({{1e300, 0.0}, {0.25e300, 0.0}}),
        small({{0.0, 1e-310}, {0.0, 2.0}, {-1.0, 1e-310}});
    if (!torch::globalContext().setFlushDenormal(true)) {
        return;
    }
    // with the flushed products alone the first point would be inside
    const std::vector<double> far = priv_point_states(C, large).data();
    const std::vector<double> near = priv_point_states(C, small).data();
    torch::globalContext().setFlushDenormal(false);
    test::check(far == std::vector<double>{2, 2}, "large points on a flushed row stay open");
    test::check(near == std::vector<double>{1, 0, 1}, "subnormal numbers flushed to zero");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    for (const std::string &name : test::backends()) {
        if (name == "eigen") {
            continue;
        }
        const BackendScope scope(name);
        aux_autocast(name == "torch:cuda");
        aux_flush();
    }
    return test::finish("polytope contains points torch");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
