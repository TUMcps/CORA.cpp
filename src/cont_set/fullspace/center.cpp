// center - the center of the whole space, as CORA's fullspace.center
//
// CORA returns NaN in R^0, as MATLAB has no vector of length 0 there; CORA.cpp returns the empty
// vector (0), as CORALean does.
//
// Syntax:
//           Tensor c = F.center();
//
// Inputs:
//           -
//
// Outputs:
//           c - the origin (n)
//
// See also: interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Tensor Fullspace::center_impl() const { return Tensor::zeros({n_}); }


} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
