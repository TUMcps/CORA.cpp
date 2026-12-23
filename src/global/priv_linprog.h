// priv_linprog - a test hook that changes the answers of linprog
//
// linprog only proposes: whoever turns its answer into a set, a bound or a verdict checks it. The
// property tests replace the answers by wrong ones and require a sound result or an error.
//
// Syntax:
//           detail::priv_tamper_linprog(tamper)
//           detail::priv_tamper_linprog({})
//
// Inputs:
//           tamper - a change of every result of linprog_costs; none: the results as solved
//
// Outputs:
//           -
//
// See also: linprog

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has no such tests

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/global/linprog.h"

#include <functional>

namespace cora::detail {

/// Sets the change of every result of linprog_costs, for all threads; not while programs run.
void priv_tamper_linprog(std::function<void(const LinProg &, LinProgResult &)> tamper);

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
