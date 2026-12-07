// test_tensor_gradients_torch - not differentiable operations detach and warn once, or fail
//
// On torch, an operation tagged not_differentiable that gets a tensor needing gradients computes
// on the detached tensor and warns once per operation; under GradientsScope it is an error.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope scope("torch");
    int warnings = 0;
    const WarningHandler previous =
        set_warning_handler([&](const std::string &id, const std::string &) {
            if (id == "CORA:notDifferentiable") {
                ++warnings;
            }
        });
    const Tensor x = from_torch(torch::randn({3, 4}, torch::kDouble).requires_grad_(true));
    check(x.requires_grad(), "a tensor that needs gradients");
    const Tensor order = x.argsort(-1);
    check(!order.requires_grad(), "argsort's result carries no gradient");
    (void)x.argsort(0);
    (void)x.argmax(-1);
    check(warnings == 2, "one warning per operation: " + std::to_string(warnings));
    check(x.sort(-1).requires_grad(), "sort, piecewise, keeps its gradient");
    {
        const GradientsScope strict;
        check(test::raises([&] { (void)x.argsort(-1); }, Error::not_supported),
              "strict gradients: an error");
        // a differentiable operation is fine in the strict scope
        check(x.abs().requires_grad(), "a differentiable operation is fine when strict");
    }
    check(!x.argsort(-1).requires_grad(), "outside the scope, a warning again (already given)");
    check(warnings == 2, "and no second warning");
    // comparisons are piecewise: a mask, silently, also when strict, and where keeps the gradient
    {
        const GradientsScope strict;
        const Tensor y = from_torch(torch::randn({3, 4}, torch::kDouble).requires_grad_(true));
        const Tensor mask = x.less_equal(y);
        check(!mask.requires_grad(), "a mask carries no gradient");
        for (const Tensor &t : {x.less(y), x.greater(y), x.equal(y), x.not_equal(y),
                                x.greater_equal(y), x.isfinite(), x.isnan(), x.isinf()}) {
            check(!t.requires_grad(), "every mask carries no gradient");
        }
        // where picks x where the mask holds, else y: each gets the gradient of its entries
        const Tensor m = Tensor::where(mask, x, y);
        check(m.requires_grad(), "where through a mask keeps the gradient of its branches");
        const torch::Tensor tx = to_torch(x), ty = to_torch(y);
        const torch::Tensor loss = to_torch(m).sum();
        const std::vector<torch::Tensor> g =
            torch::autograd::grad({loss}, {tx, ty}, {}, false, false, true);
        const torch::Tensor expected = to_torch(mask);
        check(torch::allclose(g[0], expected) && torch::allclose(g[1], 1 - expected),
              "the gradient goes to the branch taken");
    }
    // none of the masks warned
    check(warnings == 2, "comparisons give no warning: " + std::to_string(warnings));
    std::size_t tagged = 0;
    for (const OpInfo &op : tensor_ops()) {
        tagged += op.gradient == Gradient::not_differentiable;
    }
    check(tagged > 0 && tensor_ops().size() == kOpCount, "the table lists every operation");
    set_warning_handler(previous);
    return test::finish("tensor gradients (libtorch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
