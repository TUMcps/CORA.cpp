// test_zonotope_volume_torch - zonotope volume: gradients through torch

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "zonotope_gradients.h"

#include <vector>

using namespace cora;
using namespace cora::sets;
using test::Inputs;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The exact sum of |det| and the Alamo bound are differentiable in the generators.
void volume_gradient() {
    const std::vector<torch::Tensor> Z = test::random_zonotope_rows(2, 4);
    test::gradcheck(
        "volume (exact)", [](const Inputs &x) { return Inputs{Zonotope(x[0], x[1]).volume()}; }, Z);
    test::gradcheck(
        "volume (alamo)",
        [](const Inputs &x) { return Inputs{Zonotope(x[0], x[1]).volume("alamo")}; }, Z);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(44);
    volume_gradient();
    return test::finish("zonotope volume (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
