// contains - whether a polygon holds points, as CORA's contains_
//
// Each point lies in a vertex triangle of some piece (CORALean's Polygon.containsPoint: a left
// turn a, b, c and the point on the inner side of each edge, at every ordered triple).
// A boundary point counts. CORA's tol and the containment of sets are not ported.
//
// Syntax:
//           bool b = pgon.contains(p);
//           bool b = pgon.contains(p, tol);
//
// Inputs:
//           p - points (..., 2)
//           tol - only 0 (default: unset)
//
// Outputs:
//           b - whether all points lie in the polygon
//
// See also: is_intersecting, priv_piece_holds

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polygon::contains are wrong.
void aux_check_inputs(const Tensor &p, const Tol &tol) {
    if (!(p.defined() && p.ndim() >= 1 && p.size(-1) == 2)) {
        CORA_FAIL(Error::dimension_mismatch, std::string("contains: the points must be (..., 2)"));
    }
    if (!(!tol || *tol == 0)) {
        CORA_FAIL(Error::not_supported,
                  std::string("contains: only tol = 0 is supported, as in CORALean"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Polygon::contains(const Tensor &p, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p, tol);
    }

    // 1. the pieces
    const std::vector<Piece> hosts = priv_hosts(*this);
    // 2. the points
    const std::vector<double> x = p.data();
    // 3. every point in some piece
    for (std::size_t r = 0; 2 * r < x.size(); ++r) {
        bool held = false;
        for (const Piece &v : hosts) {
            held = held || priv_piece_holds(v, {x[2 * r], x[2 * r + 1]});
        }
        if (!held) {
            return false;
        }
    }
    // 4. contained
    return true;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
