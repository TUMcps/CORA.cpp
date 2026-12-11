// is_full_dim - whether a polygon has an interior
//
// True if some piece has three distinct vertices whose orientation is nonzero (a triangle with
// area). The tolerance is not used.
//
// Syntax:
//           b = pgon.is_full_dim();
//           b = pgon.is_full_dim(tol);
//
// Inputs:
//           pgon - a polygon
//           tol - nonnegative; checked, changes nothing; default: the repository tolerance
//             (docs/architecture.md)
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
// CORALean: ContSet/Polygon/Float/Operations/IsFullDim.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/geometry.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polygon/polygon.h"
#include "sets/polygon/private/priv.h"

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
