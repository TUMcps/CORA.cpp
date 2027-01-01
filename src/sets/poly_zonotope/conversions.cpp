// conversions - the constructors of a polynomial zonotope from another set
//
// Every constructor forwards to the member that computes the polynomial zonotope:
// Z.poly_zonotope(), I.zonotope(), cz.poly_zonotope(), C.poly_zonotope(), E.poly_zonotope(),
// P.poly_zonotope(), bundle.poly_zonotope() and Taylm::poly_zonotope(T).
//
// Zonotopes, intervals and constrained zonotopes of tensors keep the shape of the elements; matrix
// sets become sets of tensors of two axes.
//
// Syntax:
//           PolyZonotope pZ(Z);
//           PolyZonotope pZ(I);
//           PolyZonotope pZ(cz);
//           PolyZonotope pZ(C);
//           PolyZonotope pZ(ell);
//           PolyZonotope pZ(P);
//           PolyZonotope pZ(bundle);
//           PolyZonotope pZ(T);
//           PolyZonotope X(S);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           I - an interval of dimension n, not empty and not an interval matrix
//           cz - a constrained zonotope of dimension n, not a batch
//           C - a capsule of dimension n, not a batch
//           ell - an ellipsoid of dimension n, not a batch
//           P - a bounded polytope of dimension n, not a batch
//           bundle - a zonotope bundle of dimension n, not a batch
//           T - the Taylor models of the n coordinates, a list (Error::wrong_value if empty)
//           S - a spectrahedral shadow of dimension n: the set of S.zonotope(), which holds it
//
// Outputs:
//           pZ - the polynomial zonotope of the set, with dependent generators only: E = I and new
//             identifiers (fresh_ids) for Z and I; else that of the member function named above
//
// See also: poly_zonotope, Zonotope::poly_zonotope, Interval::zonotope, Taylm::poly_zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA.cpp only: the converting constructors only forward to the other set class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The zonotope of the interval, an interval matrix with its shape.
Zonotope aux_zonotope(const Interval &I) {
    if (I.elem_rank() == 2) {
        const Zonotope Z = with_tensor_shape(I, Shape{I.elem_shape().numel()}).zonotope();
        return with_tensor_shape(Z, I.elem_shape());
    }
    return I.zonotope();
}

} // namespace


// ===========================================  MAIN  =========================================== //

// the zonotope and the interval forward to the members that compute the set
PolyZonotope::PolyZonotope(const Zonotope &Z) : PolyZonotope(Z.poly_zonotope()) {}

PolyZonotope::PolyZonotope(const Interval &I) : PolyZonotope(aux_zonotope(I)) {}

PolyZonotope::PolyZonotope(const std::vector<Taylm> &T) : PolyZonotope(Taylm::poly_zonotope(T)) {}

PolyZonotope::PolyZonotope(const ConZonotope &cz) : PolyZonotope(cz.poly_zonotope()) {
    // 1. with the shape of the elements
    share_tensor_shape(cz);
}

PolyZonotope::PolyZonotope(const Capsule &C) : PolyZonotope(C.poly_zonotope()) {}

PolyZonotope::PolyZonotope(const Ellipsoid &E) : PolyZonotope(E.poly_zonotope()) {}

PolyZonotope::PolyZonotope(const Polytope &P) : PolyZonotope(P.poly_zonotope()) {}

PolyZonotope::PolyZonotope(const ZonoBundle &bundle) : PolyZonotope(bundle.poly_zonotope()) {}

PolyZonotope::PolyZonotope(const SpectraShadow &S) : PolyZonotope(S.zonotope()) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
