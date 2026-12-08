// stl_sort_names - names sorted shortest first, then alphabetically, each once
//
// The names are sorted by length, names of one length alphabetically, and a name that occurs more
// than once is kept once. The vector is changed in place.
//
// Syntax:
//           stl_sort_names(names);
//
// Inputs:
//           names - the names of variables, sorted in place
//
// Outputs:
//           names - the same vector, sorted, without duplicates
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Stl, split from stl.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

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
