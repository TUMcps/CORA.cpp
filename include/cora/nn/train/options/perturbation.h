// perturbation - the noise ball of the robust training methods
//
// The perturbation of an input of a robust method: the radius of the ball at the end of the
// trainer's ramp-up, cut to the input space [input_inf, input_sup]. At noise 0 every method is the
// point loss.
//
// Syntax:
//           Perturbation p{.noise = 0.1};
//
// Options:
//           noise - the radius at the end of the ramp-up; default: 0
//           input_inf - the lower bound of the input space (in); undefined: 0
//           input_sup - the upper bound of the input space (in); undefined: 1
//
// See also: set_options.h, madry_options.h
//
// References: none (the options of a call, not a method)

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA keeps noise and the input bounds in the options of train

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

namespace cora::nn {
/// The noise ball of the robust methods: the radius at the end of the trainer's ramp-up, cut to the
/// input space [input_inf, input_sup] ((in) or undefined: [0, 1]).
struct Perturbation {
    /// The standard deviation of the noise on the input.
    double noise = 0.0;

    /// The lower bounds of the input.
    Tensor input_inf = Tensor();

    /// The upper bounds of the input.
    Tensor input_sup = Tensor();
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
