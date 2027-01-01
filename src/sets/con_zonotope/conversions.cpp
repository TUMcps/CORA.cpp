// conversions - the constructors of a constrained zonotope from another set
//
// Each forwards to the member of the other set that computes the constrained zonotope; a zonotope
// has no constraints, so its center and generators are used as they are.
//
// Syntax:
//           ConZonotope cz(Z);
//           ConZonotope cz(I);
//           ConZonotope cz(P);
//           ConZonotope cz(P, method);
//           ConZonotope cz(P, method, box);
//           ConZonotope cz(bundle);
//           ConZonotope X(S);
//
// Inputs:
//           Z - a zonotope of dimension n
//           I - an interval of dimension n
//           P - a bounded polytope of dimension n
//           bundle - a zonotope bundle of dimension n
//           method - how the polytope is converted:
//             "exact:supportFunc" (default)   interval enclosure of the set, rows as constraints
//             "exact:vertices"                interval enclosure of the vertices, slack from
//                                             their extremes
//           box - an interval that contains P, used by "exact:supportFunc"; default: the interval
//             enclosure of P
//           S - a spectrahedral shadow of dimension n: the set of S.zonotope(), which holds it
//
// Outputs:
//           cz - the constrained zonotope: the set itself, exact for every conversion
//
// See also: con_zonotope, Polytope::con_zonotope, ZonoBundle::con_zonotope, Interval::zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/conZonotope.m
// CORA: contSet/@zonotope/conZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Shapes ------------------------------------------------------------------------------------------

/// Z as a zonotope of vectors: a matrix zonotope as that of its entries in C order.
Zonotope aux_vectors(const Zonotope &Z) {
    return Z.elem_rank() == 2 ? with_tensor_shape(Z, Shape{Z.dim()}) : Z;
}

/// I as an interval of vectors, likewise.
Interval aux_vectors(const Interval &I) {
    return I.elem_rank() == 2 ? with_tensor_shape(I, Shape{I.elem_shape().numel()}) : I;
}

/// The shape of the elements of a zonotope or an interval: of matrices or of tensors.
template <class S>
Shape aux_shape(const S &set) {
    return set.elem_rank() == 2 ? set.elem_shape() : set.tensor_shape();
}

} // namespace


// ===========================================  MAIN  =========================================== //

// a matrix zonotope enters as the zonotope of its entries, which remembers the shape (r, c)
ConZonotope::ConZonotope(const Zonotope &Z)
    : ConZonotope(aux_vectors(Z).center(), aux_vectors(Z).generators()) {
    // 1. with the shape of the elements
    set_tensor_shape(aux_shape(Z));
}

// an interval of matrices enters as that of its entries, too
ConZonotope::ConZonotope(const Interval &I) : ConZonotope(aux_vectors(I).zonotope()) {
    // 1. with the shape of the elements
    set_tensor_shape(aux_shape(I));
}

ConZonotope::ConZonotope(const Polytope &P, const std::string &method,
                         const std::optional<Interval> &box)
    : ConZonotope(P.con_zonotope(method, box)) {}

ConZonotope::ConZonotope(const ZonoBundle &bundle) : ConZonotope(bundle.con_zonotope()) {}

ConZonotope::ConZonotope(const SpectraShadow &S) : ConZonotope(S.zonotope()) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
