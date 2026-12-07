// test_zonotope_reduce_under_approx_torch - zonotope reduce_under_approx: gradients through torch
//
// The generators to merge are chosen on the values; given the choice the result is linear in
// the generators ("kochdumper", "raghuraman") or a smooth function of them ("yang").

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "zonotope_gradients.h"

using namespace cora;
using namespace cora::sets;
using test::Inputs;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(56);
    const auto input = test::random_zonotope_rows(2, 6);
    for (const char *method : {"kochdumper", "raghuraman", "yang"}) {
        test::gradcheck(
            std::string("reduce_under_approx ") + method,
            [method](const Inputs &x) {
                return test::parts(Zonotope(x[0], x[1]).reduce_under_approx(method, 1.5));
            },
            input);
    }
    return test::finish("zonotope reduce_under_approx (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
