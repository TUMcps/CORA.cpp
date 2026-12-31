// methods - the methods of a constrained polynomial zonotope that are chosen by name
//
// One table per operation (cora/global/methods.h): the operation calls the method of the given name
// from it, and an own method is added to it.
//
// Syntax:
//           methods::con_poly_zono_<operation>().add(name, f);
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
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"

#include <optional>

namespace cora::sets::methods {

/// The contractions of the factors (rescale, con_zonotope, polytope, zonotope,
/// is_empty_by_contraction): the part of D that may solve -b + A a^EC = 0, or none. An own one is
/// checked to lie in D, not to keep every solution.
Methods<std::optional<Interval>(const Tensor &A, const Tensor &b, const Exponents &EC,
                                const Interval &D)> &
con_poly_zono_contraction();

/// The methods of ConPolyZono::support_function and support_function_range: the range of d'x.
Methods<Interval(const ConPolyZono &S, const Tensor &d, int splits)> &
con_poly_zono_support_function();

/// The methods of ConPolyZono::interval: an interval that contains S.
Methods<Interval(const ConPolyZono &S)> &con_poly_zono_interval();

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
