// test_zonotope_tensor_multiplication_zono_torch - tensor_multiplication_zono: gradients

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "tensor_lists.h"
#include "testing.h"
#include "zonotope_gradients.h"

#include <vector>

using namespace cora;
using namespace cora::sets;
using test::Inputs;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sum of the results for the center and a generator of the tensor zonotope: differentiable.
void tensor_multiplication_zono_gradient() {
    const std::vector<torch::Tensor> Z = test::random_zonotope_rows(2, 2);
    const torch::Tensor M = torch::randn({2, 2, 2, 2}, torch::kDouble);
    const torch::Tensor M1 = torch::randn({2, 2, 2, 2}, torch::kDouble);
    test::gradcheck("tensor_multiplication_zono",
                    [](const Inputs &x) {
                        const Zonotope centered(x[0] * 0.0, x[1]);
                        return test::parts(
                            centered.tensor_multiplication_zono(x[2], {x[3]}, test::triples(2)));
                    },
                    {Z[0], Z[1], M, M1});
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(42);
    tensor_multiplication_zono_gradient();
    return test::finish("zonotope tensor_multiplication_zono (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
