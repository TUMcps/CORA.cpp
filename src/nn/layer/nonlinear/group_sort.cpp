// group_sort - the group sort, an activation layer of a neural network
//
//           y = (sort(x_1..x_g), sort(x_(g+1)..x_(2g)), ...)  (ascending)
//
// An activation of a network's list (layer.h): it takes its size from the layer before, at the
// start of a network from its argument; after a linear layer it is the activation of that layer's
// pair, anywhere else it gets the identity map. The consecutive neurons of each group of group_size
// are sorted ascending; points and backpropagation only, there is no set version. Raises
// Error::wrong_input_in_constructor if the group size is below 1.
//
// Syntax:
//           L = GroupSort();
//           L = GroupSort(group_size);
//           L = GroupSort(group_size, size);
//
// Inputs:
//           group_size - the number of consecutive neurons sorted together; optional, default: 2
//           size - the number of inputs; optional, default: those of the layer before (-1)
//
// Outputs:
//           L - the layer, an entry of a network's list
//
// See also: layer.h, cora/nn/neural_network/neural_network.h
//
// References: none (the paper CORA cites is on the training, not the sorting)

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/nnGroupSortLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/nonlinear/group_sort.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/options/activation.h"

#include <cstdint>
#include <string>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the group size is below 1.
void aux_check_inputs(int64_t group_size) {
    if (!(group_size >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the group sort needs a group size >= 1, got " + std::to_string(group_size));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

GroupSort::GroupSort(int64_t group_size, int64_t size)
    : AnyLayer(Activation::group_sort, "group_sort", size) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(group_size);
    }

    // 1. the group goes with the linear map of the pair
    group_size_ = group_size;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
