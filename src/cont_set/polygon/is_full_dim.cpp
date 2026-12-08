// is_full_dim - whether a polygon has an interior, as CORA's isFullDim
//
// Some piece has three distinct vertices whose orientation is nonzero (CORALean's
// Polygon.isFullDim, the six products of orientBounds). tol is not used, as in CORALean.
//
// Syntax:
//           bool b = pgon.is_full_dim();
//
// Inputs:
//           tol - not used
//
// Outputs:
//           b - whether some piece has an area
//
// See also: volume

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/global/tensor/tolerance.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool Polygon::is_full_dim_impl(Tol) const {
    // 1. some piece with an interior
    for (const Piece &p : priv_hosts(*this)) {
        for (const Point &a : p) {
            for (const Point &b : p) {
                for (const Point &c : p) {
                    const double o = priv_orient(a, b, c);
                    if (priv_distinct(a, b, c) && (0.0 < o || o < 0.0)) {
                        return true;
                    }
                }
            }
        }
    }
    // 2. none
    return false;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
