// test_layer_group_sort - the group sort layer: each group of consecutive neurons sorted ascending
//
// After a linear layer the group sort is that layer's activation, its group size on the map; at the
// start it gets the identity map; a group size below 1 is refused.

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/nnGroupSortLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/group_sort.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void sorted_groups(const std::string &b) {
    const Tensor x({{3.0, 1.0, 2.0, 0.0, 5.0, 4.0}});
    check(test::close(NeuralNetwork({GroupSort(3, 6)}).evaluate(x), {1.0, 2.0, 3.0, 0.0, 4.0, 5.0},
                      0.0),
          b + ": groups of three");
    check(test::close(NeuralNetwork({GroupSort(2, 6)}).evaluate(x), {1.0, 3.0, 0.0, 2.0, 4.0, 5.0},
                      0.0),
          b + ": groups of two");
    // after a linear layer: one pair, the group size on its map
    const NeuralNetwork after(
        {Linear(Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor({0.0, -1.0})), GroupSort()});
    check(after.num_layers() == 1 && after.layers()[0].group_size == 2 &&
              after.activations()[0] == Activation::group_sort,
          b + ": the activation of the linear layer");
    check(test::close(after.evaluate(Tensor({{0.5, 0.25}})), {-0.75, 0.5}, 0.0),
          b + ": on a point");
}

void wrong_inputs_are_refused(const std::string &b) {
    check(test::raises([] { GroupSort(0, 2); }, Error::wrong_input_in_constructor),
          b + ": a group of no neurons");
    check(test::raises([] { NeuralNetwork({GroupSort()}); }, Error::wrong_input_in_constructor),
          b + ": no size at the start");
    {
        // a valid call without checks
        ChecksScope off(false);
        check(NeuralNetwork({GroupSort(2, 2)}).output_dim() == 2,
              b + ": a valid call without checks");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        sorted_groups(b);
        wrong_inputs_are_refused(b);
    });
    return test::finish("GroupSort layer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
