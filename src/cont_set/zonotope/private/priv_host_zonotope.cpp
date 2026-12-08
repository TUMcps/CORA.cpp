// priv_host_zonotope - the numbers of a zonotope on the host
//
// The host algorithms run a linear program or a search.
//
// Syntax:
//           HostZonotope H = priv_host_zonotope(Z);
//
// Inputs:
//           Z - a single zonotope (no batch)
//
// Outputs:
//           H - center (n) and generators (n x m row-major) as doubles, for host algorithms
//
// See also: priv_zonotope_norm

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB hands its matrices to the solver as they are

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

HostZonotope priv_host_zonotope(const Zonotope &Z) {
    // 1. the dimension, the numbers of generators, the center, and the n x m generator columns
    return {Z.dim(), Z.nr_generators(), Z.center().data(),
            Z.generators().matrix_transpose().data()};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
