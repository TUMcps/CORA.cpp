// is_polytope - whether a polynomial zonotope is a polytope
//
// True only where it is proven: in one dimension (a compact connected set is an interval), and
// where no factor appears in two dependent generators (every monomial then ranges over its own
// interval, so the set is a zonotope, also with exponents above 1). The independent generators add
// a zonotope. False for every other set, which may still be a polytope: CORA tests the images of
// the factor corners, which accepts non-convex sets (CORALean
// PolyZonotope.isPolytopeCex_coraAccepts) and rejects every exponent above 1.
//
// Syntax:
//           res = pZ.is_polytope();
//
// Inputs:
//           pZ - a polynomial zonotope
//
// Outputs:
//           res - true if the set is proven to be a polytope, false otherwise
//
// See also: polytope, vertices

// Authors:       Claude Sonnet 5.5
// Written:       18-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/isPolytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <cstddef>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether no factor has a positive exponent in two generators (E has one row per generator).
bool aux_disjoint_factors(const Exponents &E, std::size_t p) {
    std::vector<bool> used(p, false);
    for (const std::vector<int> &row : E) {
        for (std::size_t k = 0; k < p; ++k) {
            if (row[k] > 0 && used[k]) {
                return false;
            }
            used[k] = used[k] || row[k] > 0;
        }
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool PolyZonotope::is_polytope() const {
    // check inputs
    InputChecks checks;

    // 1. an interval in one dimension, a zonotope if the monomials share no factor
    return dim() == 1 || aux_disjoint_factors(E_, id_.size());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
