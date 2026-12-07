// stl_sort_names - the stl_sort_names of Stl
//
// Syntax:
//           stl_sort_names(names);
//
// Inputs:
//           names - a std::vector<std::string>
//
// Outputs:
//           -
//
// See also: stl

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Stl, split from stl.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

void stl_sort_names(std::vector<std::string> &names) {
    // 1. sort by length, then alphabetically
    std::sort(names.begin(), names.end(), [](const std::string &a, const std::string &b) {
        return a.size() != b.size() ? a.size() < b.size() : a < b;
    });
    // 2. remove duplicates
    names.erase(std::unique(names.begin(), names.end()), names.end());
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
