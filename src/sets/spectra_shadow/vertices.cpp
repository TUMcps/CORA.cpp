// vertices - the vertices of a polytope around a spectrahedral shadow
//
// Those of the outer polytope in the dimensions 1 to 3, else those of the box: their hull holds
// the set. The set must be bounded.
//
// Syntax:
//           Tensor V = S.vertices();
//
// Inputs:
//           S - a spectrahedral shadow of dimension n
//
// Outputs:
//           V - the vertices (p, n)
//
// Guarantee: outer
//
// See also: spectra_shadow

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor SpectraShadow::vertices_impl() const {
    // 1. the outer polytope of the plane and of space, else the box
    return dim() >= 1 && dim() <= 3 ? polytope("outer").vertices() : interval().vertices();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
