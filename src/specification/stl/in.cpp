// in - the formula that a state lies in a set
//
// The set is converted to its polytope (an interval, a zonotope, a polytope, a constrained
// zonotope or a zonotope bundle) and the formula is polytope2stl of it: the conjunction of its
// rows over the expressions of x. Raises Error::not_supported for another class of set and
// Error::wrong_value if x does not have one expression per dimension of S.
//
// Syntax:
//           phi = Stl::in(x, S);
//
// Inputs:
//           x - the state, one expression per dimension of S (StlExpr::variables)
//           S - an Interval, Zonotope, Polytope, ConZonotope or ZonoBundle
//
// Outputs:
//           phi - the formula that x lies in S
//
// See also: polytope2stl, convert2set

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/in.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/stl.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The polytope of a set of one of the polyhedral classes.
Polytope aux_polytope(const Set &S) {
    if (S.is<Polytope>()) {
        return S.as<Polytope>();
    }
    if (S.is<Interval>()) {
        return Polytope(S.as<Interval>());
    }
    if (S.is<Zonotope>()) {
        return Polytope(S.as<Zonotope>());
    }
    if (S.is<ConZonotope>()) {
        return Polytope(S.as<ConZonotope>());
    }
    return Polytope(S.as<ZonoBundle>());
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the set is of another class or x does not fit its dimension.
void aux_check_inputs(const std::vector<StlExpr> &x, const Set &S) {
    if (!(S.is<Polytope>() || S.is<Interval>() || S.is<Zonotope>() || S.is<ConZonotope>() ||
          S.is<ZonoBundle>())) {
        CORA_FAIL(Error::not_supported, "a set of class " + S.class_name() +
                                            " has no formula; give an interval, zonotope, "
                                            "polytope, constrained zonotope or zonotope bundle");
    }
    if (!(static_cast<int64_t>(x.size()) == S->dim())) {
        CORA_FAIL(Error::wrong_value, "the state has " + std::to_string(x.size()) +
                                          " expressions, the set " + std::to_string(S->dim()) +
                                          " dimensions");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Stl Stl::in(const std::vector<StlExpr> &x, const Set &S) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x, S);
    }

    // 1. the rows of the polytope of the set
    return polytope2stl(x, aux_polytope(S));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
