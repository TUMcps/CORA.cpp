// methods - the methods of the operations of a Taylor model that are chosen by name
//
// One table per operation (cora/global/methods.h): the operation calls the method of the given name
// from it, and an own method is added to it.
//
// Syntax:
//           methods::taylm_<operation>().add(name, f);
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
#include "cora/sets/taylm/taylm.h"

#include <array>

namespace cora::sets::methods {

/// The methods of Taylm::interval: the lower and the upper bound of T. Of an own one it is checked
/// that they are ordered, not that they enclose.
Methods<std::array<double, 2>(const Taylm &T, double eps)> &taylm_interval();

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
