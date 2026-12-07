// test_capsule_project_torch - Capsule project, support_function, zonotope: torch gradients

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "capsule_gradients.h"
#include "cont_set/zonotope/zonotope_gradients.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <vector>

using namespace cora;
using namespace cora::sets;
using test::Inputs;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(217);
    test::gradcheck(
        "project",
        [](const Inputs &x) { return test::parts(test::capsule(x).project({2, 0}).as<Capsule>()); },
        test::random_capsule_parts(3));
    std::vector<torch::Tensor> d = test::random_capsule_parts(3);
    d.push_back(torch::randn({3}, torch::kDouble));
    test::gradcheck(
        "support_function",
        [](const Inputs &x) { return Inputs{test::capsule(x).support_function(x[3])}; }, d);
    test::gradcheck(
        "zonotope", [](const Inputs &x) { return test::parts(test::capsule(x).zonotope()); },
        test::random_capsule_parts(3));
    return test::finish("capsule project (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
