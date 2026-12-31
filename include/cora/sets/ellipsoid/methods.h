// methods - the methods of the operations of an ellipsoid that are chosen by name
//
// One table per operation (cora/global/methods.h): the operation calls the method of the given name
// from it, and an own method is added to it.
//
// Syntax:
//           methods::ellipsoid_<operation>().add(name, f);
//
// Inputs:
//           name - the name of the method: letters, digits, '_', '-' and '.'
//           f - the method, with the arguments of the table or the first of them
//
// See also: cora/global/methods.h, cora::help("register")

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its methods by fixed strings.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/zonotope/zonotope.h"
#include <cstdint>
#include <optional>
#include <vector>

namespace cora::sets::methods {

/// The methods of Ellipsoid::enclose_points. Of an own one the dimension and NaN are checked, not
/// that it holds the points.
Methods<Ellipsoid(const Tensor &points)> &ellipsoid_enclose_points();

/// A method of Ellipsoid::zonotope.
using Zonotopes = Methods<Zonotope(const Ellipsoid &E, std::optional<int64_t> m)>;

/// The methods of Ellipsoid::zonotope. Of an own one the dimension and NaN are checked, not that it
/// lies around or inside E.
Zonotopes &ellipsoid_zonotope();

/// The methods of Ellipsoid::plus of ellipsoids. Of an own one the dimension and NaN are checked,
/// not that it lies around or inside the sum.
Methods<Ellipsoid(const Ellipsoid &E, const std::vector<Ellipsoid> &list, const Tensor &L)> &
ellipsoid_plus();

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
