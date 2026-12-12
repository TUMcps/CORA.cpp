// point_options - training at points
//
// The loss of the outputs at the points: the objective only. It is also what every robust method
// does at noise 0. Choose it for a standard training without a guarantee.
//
// Syntax:
//           PointOptions point;
//
// Options:
//           objective - the loss; default: mse
//
// See also: set_options.h, method_options.h
//
// References: none (the options of a call, not a method)

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's method 'point' has no options of its own

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/train/options/objective.h"

namespace cora::nn {
/// The loss of the outputs at the points ('point'); also what a robust method does at noise 0.
struct PointOptions {
    /// The objective of the point-based training.
    Objective objective;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
