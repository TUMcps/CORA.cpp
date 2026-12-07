// conversions - the constructors of Ellipsoid that only forward to another set class
//
// See also: ellipsoid

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: the converting constructors only forward to the other set class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/within_tol.h"
#include "global/format.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Ellipsoid::Ellipsoid(const Polytope &P, const std::string &method)
    : Ellipsoid(P.ellipsoid(method)) {}

Ellipsoid::Ellipsoid(const Capsule &C, const std::string &method)
    : Ellipsoid(C.ellipsoid(method)) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
