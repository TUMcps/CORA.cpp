// priv_contains_exact - which points a polytope in halfspace form holds, decided exactly
//
// Every row is decided in exact arithmetic: a_i x <= b_i and ae_i x = be_i, so that both answers
// are proofs: a point on the boundary is inside, one that misses a row by less than any tolerance
// is outside. The same code on every backend. Polytope::contains takes it for points at the
// tolerance 0; "inside" within a larger tolerance carries no certificate.
//
// Syntax:
//           std::vector<double> flags = priv_contains_exact(H, points);
//
// Inputs:
//           H - a single polytope in halfspace form, finite numbers
//           points - rows of n finite numbers
//
// Outputs:
//           flags - per point 1 if it lies in the polytope, else 0
//
// See also: Polytope::contains

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA decides in floating point, up to a tolerance
// CORALean: ContSet/HPolytope/Float/Operations/ContainsPoint.lean (without error boxes)
// CORA.cpp: coracpp/polytope/contains_exact

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/exact_rational.h"
#include "sets/polytope/private/priv.h"

#include <cstddef>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sign of a x - b in exact arithmetic.
int aux_sign(const Row &a, const Row &x, double b, ExactSum &sum) {
    sum.clear();
    sum.add(-b);
    for (std::size_t j = 0; j < x.size(); ++j) {
        sum.add_product(a[j], x[j]);
    }
    return sum.sign();
}

/// Whether x satisfies every inequality and every equality of H.
bool aux_holds(const HostH &H, const Row &x, ExactSum &sum) {
    for (std::size_t i = 0; i < H.b.size(); ++i) {
        if (aux_sign(H.A[i], x, H.b[i], sum) > 0) {
            return false;
        }
    }
    for (std::size_t i = 0; i < H.be.size(); ++i) {
        if (aux_sign(H.Ae[i], x, H.be[i], sum) != 0) {
            return false;
        }
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<double> priv_contains_exact(const HostH &H, const Rows &points) {
    // 1. one exact sum, cleared per row
    ExactSum sum;
    // 2. a flag per point
    std::vector<double> flags;
    flags.reserve(points.size());
    // 3. decided row by row
    for (const Row &x : points) {
        flags.push_back(aux_holds(H, x, sum) ? 1.0 : 0.0);
    }
    // 4. the flags
    return flags;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
