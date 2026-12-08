// representsa - whether a polygon is also a set of another type, as CORA's representsa_
//
// emptySet: no piece has a vertex (CORALean Polygon.representsaEmptySet); polygon: always.
// The other types are not ported.
//
// Syntax:
//           bool b = pgon.representsa("emptySet");
//           bool b = pgon.representsa("emptySet", tol);
//
// Inputs:
//           type - "emptySet" or "polygon"
//           tol - not used
//
// Outputs:
//           b - whether the polygon is of that type
//
// See also: empty

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@polygon/representsa_.m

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
