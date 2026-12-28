// zonotope - refused: the zonotope that encloses a spectrahedral shadow
//
// The outer zonotope starts from the bounds of the set and its center, both semidefinite programs.
//
// Syntax:
//           Zonotope Z = S.zonotope();
//
// Inputs:
//           S - a spectrahedral shadow
//
// Outputs:
//           Z - none: Error::not_supported, always
//
// See also: noops

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA hands the programs to YALMIP with MOSEK or SeDuMi

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/zonotope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Zonotope SpectraShadow::zonotope() const { priv_refuse("zonotope"); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
