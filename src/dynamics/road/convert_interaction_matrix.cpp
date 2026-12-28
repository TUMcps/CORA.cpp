// convert_interaction_matrix - the blocks of every pair of inputs as one matrix
//
//           theta(x_f U_f + u_f, x_l U_l + u_l) = blocks(u_f, u_l, x_f, x_l)
//
// Syntax:
//           Tensor theta = convert_interaction_matrix(blocks);
//
// Inputs:
//           blocks - (U_f, U_l, N_f, N_l)
//
// Outputs:
//           theta - the matrix of follower by leader (m, n)
//
// See also: cora/dynamics/road/occupancy.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/interaction/convertInteractionMatrix.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/occupancy.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises unless the blocks have four axes.
void aux_check_inputs(const Tensor &blocks) {
    if (blocks.ndim() != 4) {
        CORA_FAIL(Error::dimension_mismatch, "the blocks must be (U_f, U_l, N_f, N_l)");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor convert_interaction_matrix(const Tensor &blocks) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(blocks);
    }

    // 1. the state before the input on both sides
    const Tensor ordered = blocks.permute_dims({2, 0, 3, 1});
    return ordered.reshape({blocks.size(2) * blocks.size(0), blocks.size(3) * blocks.size(1)});
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
