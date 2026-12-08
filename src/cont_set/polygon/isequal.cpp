// isequal - whether two polygons are the same region
//
// True if every piece of each polygon lies in a piece of the other, all its vertices in one vertex
// triangle. A piece that only several pieces of the other cover together gives false, so false does
// not say that the regions differ. Only tol = 0 is available (Error::not_supported otherwise).
//
// Syntax:
//           b = pgon.isequal(S);
//           b = pgon.isequal(S, tol);
//
// Inputs:
//           pgon - a polygon
//           S - a polygon
//           tol - only 0 is available; optional, default: unset
//
// Outputs:
//           b - whether the pieces cover each other
//
// See also: contains

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polygon/isequal.m
// CORALean: ContSet/Polygon/Float/Operations/IsequalPieces.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether every piece of A lies in a piece of B.
bool aux_covered(const std::vector<Piece> &A, const std::vector<Piece> &B) {
    for (const Piece &p : A) {
        bool in = false;
        for (const Piece &q : B) {
            in = in || priv_piece_subset(p, q);
        }
        if (!in) {
            return false;
        }
    }
    return true;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polygon::isequal are wrong.
void aux_check_inputs(const Tol &tol) {
    if (!(!tol || *tol == 0)) {
        CORA_FAIL(Error::not_supported,
                  std::string("isequal: only tol = 0 is supported, as in CORALean"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Polygon::isequal(const Polygon &S, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol);
    }

    // 1. the pieces of both
    const std::vector<Piece> A = priv_hosts(*this), B = priv_hosts(S);
    // 2. each covers the other
    return aux_covered(A, B) && aux_covered(B, A);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
