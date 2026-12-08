// conversions - the constructors of a polytope from another set
//
// Each forwards to the member of the other set that computes the polytope, except that of a
// polynomial zonotope, which is refused (Error::not_supported): its support function along template
// directions needs a branch and bound.
//
// Syntax:
//           Polytope P(I);
//           Polytope P(E);
//           Polytope P(F);
//           Polytope P(Z);
//           Polytope P(cz);
//           Polytope P(bundle);
//           Polytope P(C);
//           Polytope P(C, method);
//           Polytope P(poly);
//
// Inputs:
//           I - a box of dimension n, not an interval matrix; the empty box gives the empty
//             polytope
//           E - the empty set of dimension n
//           F - the whole space of dimension n
//           Z - a zonotope of dimension n
//           cz - a constrained zonotope of dimension n
//           bundle - a zonotope bundle of dimension n
//           C - a capsule of dimension n
//           poly - a polynomial zonotope of dimension n
//           method - which polytope is returned for a capsule:
//             "exact" (default)   exact for a segment, a point or dimension 1, else no_exact_alg
//             "outer"             the box in the basis of the generator
//             "inner"             Error::not_supported
//
// Outputs:
//           P - the polytope of the set, exact except for a capsule with "outer"
//
// See also: polytope, Interval::polytope, EmptySet::polytope, Fullspace::polytope,
//           Zonotope::polytope, ConZonotope::polytope, Capsule::polytope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"

#include <cmath>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Polytope::Polytope(const Interval &I) : Polytope(I.polytope()) {}

Polytope::Polytope(const PolyZonotope &)
    : Polytope(detail::refuse_conversion<Polytope>(
          "Polytope(PolyZonotope): CORA bounds the support function along template "
          "directions by a branch and bound (contSet/@polyZonotope/polytope.m)")) {}

Polytope::Polytope(const EmptySet &E) : Polytope(E.polytope()) {}

Polytope::Polytope(const Fullspace &F) : Polytope(F.polytope()) {}

Polytope::Polytope(const Zonotope &Z) : Polytope(Z.polytope()) {}

Polytope::Polytope(const ConZonotope &cz) : Polytope(cz.polytope()) {}

Polytope::Polytope(const ZonoBundle &bundle) : Polytope(bundle.polytope()) {}

Polytope::Polytope(const Capsule &C, const std::string &method) : Polytope(C.polytope(method)) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
