// representsa - whether a polygon is also a set of another class
//
// The empty set if no piece has a vertex; a polygon always. Any other type raises
// Error::not_supported.
//
// Syntax:
//           b = pgon.representsa(type);
//           b = pgon.representsa(type, tol);
//
// Inputs:
//           pgon - a polygon
//           type - the class to compare with:
//             "emptySet"   no piece has a vertex
//             "polygon"    always
//           tol - not used; optional
//
// Outputs:
//           b - whether the polygon is of that class
//
// See also: empty

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@polygon/representsa_.m
// CORALean: ContSet/Polygon/Float/Operations/RepresentsaEmptySet.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool Polygon::representsa(const std::string &type, Tol) const {
    // check inputs
    InputChecks checks;

    // 1. a polygon
    if (type == "polygon") {
        return true;
    }
    // 2. empty
    if (type == "emptySet") {
        for (const Polytope &P : pieces_) {
            if (P.V().size(0) > 0) {
                return false;
            }
        }
        return true;
    }
    // 3. not supported
    CORA_FAIL(Error::not_supported,
              "representsa: a polygon answers 'emptySet' and 'polygon' only, got '" + type + "'");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
