// volume - the area of a polygon
//
// The pieces are made disjoint (each piece minus the earlier ones, by clipping) and the areas of
// the parts are summed (shoelace formula).
//
// Syntax:
//           A = pgon.volume();
//
// Inputs:
//           pgon - a polygon
//
// Outputs:
//           A - the area of the region
//
// See also: center, priv_disjoint

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/volume_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

double Polygon::volume() const {
    // check inputs
    InputChecks checks;

    // 1. the area
    double area = 0;
    // 2. of the disjoint parts
    for (const Piece &part : priv_disjoint(priv_hosts(*this))) {
        area += priv_area(part);
    }
    // 3. the volume
    return area;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
