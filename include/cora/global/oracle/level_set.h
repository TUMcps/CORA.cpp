// level_set - lean::level_set_intersect_sound, CORALean's operations of a level set
//
// Syntax:
//           auto r = lean::level_set_intersect_sound(f, S, tol);
//           auto box = lean::level_set_tighten_domain(constraints, I);
//
// Inputs:
//           f - the constraint f(x) == 0, an expression of the states with the operations of the
//             trees
//           constraints - expressions of the states, each compared with 0 by '==', with the
//             operations of CORALean's trees
//           S - a polynomial zonotope of dimension n
//           tol - the tolerance of a point
//           I - a single interval of dimension n
//
// Outputs:
//           r - none if empty, else the box or the polynomial zonotope that holds the intersection
//           box - the cut box, none if no point of I satisfies the constraints
//
// See also: lean/request.h, sets/level_set/intersect.cpp, sets/level_set/tighten_domain.cpp

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <optional>
#include <variant>
#include <vector>

namespace cora::lean {

/// An intersection: the box, or the polynomial zonotope; none if it is empty.
using LevelSetIntersection = std::optional<std::variant<cora::sets::Interval, PolyZonotope>>;

/// levelSet.intersectSound: CORALean's LevelSet.intersectSoundFloat of f(x) = 0 and S.
LevelSetIntersection level_set_intersect_sound(const cora::tensor::Expr &f,
                                               const cora::sets::PolyZonotope &S, double tol);

/// levelSet.tightenDomain: CORALean's LevelSet.tightenDomainFloat of the constraints on I.
std::optional<cora::sets::Interval>
level_set_tighten_domain(const std::vector<cora::tensor::Expr> &constraints,
                         const cora::sets::Interval &I);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
