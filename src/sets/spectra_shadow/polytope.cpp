// polytope - refused: the polytope that encloses a spectrahedral shadow
//
// The outer polytope needs the support function in many directions, a semidefinite program each.
//
// Syntax:
//           Polytope P = S.polytope();
//
// Inputs:
//           S - a spectrahedral shadow
//
// Outputs:
//           P - none: Error::not_supported, always
//
// See also: noops

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA hands the programs to YALMIP with MOSEK or SeDuMi

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Polytope SpectraShadow::polytope() const { priv_refuse("polytope"); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
