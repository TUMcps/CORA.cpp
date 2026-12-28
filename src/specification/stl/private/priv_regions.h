// priv_regions - the unsafe regions of a predicate, as robustness and its gradient use them
//
// Syntax:
//           std::vector<StlRegion> regions = priv_unsafe_regions(pred, names);
//
// Inputs:
//           pred - a non-temporal formula
//           names - the variables, one per column of the states
//
// Outputs:
//           regions - the sets whose union is the complement of the states that satisfy pred
//
// See also: stl.h
//
// References: none (see robustness.cpp)

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       24-November-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@stl/robustness.m
// CORA: specification/@stl/gradientRobustness.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

#include <string>
#include <vector>

namespace cora::specification {

/// One constraint g(x) <= 0 of a region: linear c x - d, or sign * (e1 - e2) of a nonlinear one.
struct StlRow {
    bool linear = true;
    std::vector<double> c;
    double d = 0;
    StlExpr e1, e2;
    double sign = 1;
};

/// An unsafe region: the points where all rows hold; polytope regions use the distance to the set.
struct StlRegion {
    std::vector<StlRow> rows;
    bool level = false; ///< a level set, valued by its largest row
};

/// The unsafe regions of a predicate: the complement of its safe sets.
std::vector<StlRegion> priv_unsafe_regions(const Stl &pred, const std::vector<std::string> &names);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
