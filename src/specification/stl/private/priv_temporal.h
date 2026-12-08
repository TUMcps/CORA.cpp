// priv_temporal - a node of a temporal operator over one or two formulas and a window
//
// Syntax:
//           Stl phi = priv_temporal(StlKind::until, a, &b, window);
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a node of a temporal operator over one or two formulas and a window

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"

namespace cora::specification {

/// The formula of a temporal kind (until, release, finally, globally, next) over l (and r for
/// until and release) with the window.
Stl priv_temporal(StlKind kind, const Stl &l, const Stl *r, const StlInterval &window);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
