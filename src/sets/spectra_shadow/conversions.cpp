// conversions - the constructors of a spectrahedral shadow from another set
//
// Each forwards to the member of the other set that computes it, all exact.
//
// Syntax:
//           SpectraShadow S(I);
//           SpectraShadow S(Z);
//           SpectraShadow S(cz);
//           SpectraShadow S(bundle);
//           SpectraShadow S(P);
//           SpectraShadow S(E);
//           SpectraShadow S(C);
//
// Inputs:
//           I - an interval of dimension n, not an interval matrix
//           Z - a zonotope of dimension n
//           cz - a constrained zonotope of dimension n
//           bundle - a zonotope bundle of dimension n
//           P - a polytope of dimension n
//           E - an ellipsoid of dimension n
//           C - a capsule of dimension n
//
// Outputs:
//           S - the same set
//
// Guarantee: exact
//
// See also: spectra_shadow, Zonotope::spectra_shadow, Ellipsoid::spectra_shadow

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the converting constructors only forward to the other set class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

SpectraShadow::SpectraShadow(const Interval &I) : SpectraShadow(I.spectra_shadow()) {}

SpectraShadow::SpectraShadow(const Zonotope &Z) : SpectraShadow(Z.spectra_shadow()) {}

SpectraShadow::SpectraShadow(const ConZonotope &cz) : SpectraShadow(cz.spectra_shadow()) {}

SpectraShadow::SpectraShadow(const ZonoBundle &bundle) : SpectraShadow(bundle.spectra_shadow()) {}

SpectraShadow::SpectraShadow(const Polytope &P) : SpectraShadow(P.spectra_shadow()) {}

SpectraShadow::SpectraShadow(const Ellipsoid &E) : SpectraShadow(E.spectra_shadow()) {}

SpectraShadow::SpectraShadow(const Capsule &C) : SpectraShadow(C.spectra_shadow()) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
