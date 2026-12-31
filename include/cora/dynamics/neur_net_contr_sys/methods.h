// methods - the methods of the operations of a neural-network-controlled system chosen by name
//
// One table per operation (cora/global/methods.h): the operation calls the method of the given name
// from it, and an own method is added to it.
//
// Syntax:
//           methods::neur_net_contr_sys_verify_split().add(name, f);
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

#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/global/methods.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>

namespace cora::dynamics::methods {

/// The rules that pick the dimension in which verify cuts a box of initial states
/// (VerifySplit::rule). Every cut covers the box, so a verdict stays proven with an own one; its
/// dimension is checked.
Methods<int64_t(const NeurNetContrSys &sys, const sets::Interval &box,
                const sets::Interval &initial)> &
neur_net_contr_sys_verify_split();

} // namespace cora::dynamics::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
