// priv_set_type - the set type names that representsa takes, and whether a type is in a list
//
// See also: priv_set_type.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA.cpp only: the set-type names of representsa, kept as data.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_set_type.h"

#include <algorithm>
#include <initializer_list>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool priv_type_in(const std::string &type, std::initializer_list<const char *> types) {
    // 1. whether the type is one of the list
    return std::any_of(types.begin(), types.end(), [&](const char *t) { return type == t; });
}

bool priv_is_set_type(const std::string &type) {
    // 1. whether the type is in the list of the admissible types
    return priv_type_in(type, {"capsule",    "conPolyZono",   "conHyperplane", "conZonotope",
                               "ellipsoid",  "halfspace",     "interval",      "levelSet",
                               "polygon",    "polytope",      "polyZonotope",  "probZonotope",
                               "zonoBundle", "zonotope",      "origin",        "point",
                               "hyperplane", "parallelotope", "convexSet",     "emptySet",
                               "fullspace"});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
