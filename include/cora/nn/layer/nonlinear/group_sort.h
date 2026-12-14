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

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/layer.h"

#include <cstdint>

namespace cora::nn {
/// The group sort: groups of group_size consecutive neurons sorted ascending, an activation layer.
struct GroupSort : AnyLayer {
    /// The group sort of the group size on size values (-1: as many as the layer before gives).
    explicit GroupSort(int64_t group_size = 2, int64_t size = -1);
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
