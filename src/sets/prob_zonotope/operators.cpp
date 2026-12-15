// operators - the operators of a probabilistic zonotope: sums, maps and printing
//
// Syntax:
//           ProbZonotope R = P + P2;
//           ProbZonotope R = P + Z;
//           ProbZonotope R = Z + P;
//           ProbZonotope R = P + v;
//           ProbZonotope R = v + P;
//           ProbZonotope R = M * P;
//           ProbZonotope R = s * P;
//           std::cout << P;
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//           P2 - a probabilistic zonotope of dimension n
//           Z - a zonotope of dimension n
//           v - a point (n)
//           M - matrix (m, n)
//           s - the factor
//
// Outputs:
//           R - the sum, as plus, or the image, as linear_map (s * P maps by s I)
//
// See also: plus, linear_map, display

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <ostream>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// ========================================  operator+  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The sum of two probabilistic zonotopes.
ProbZonotope operator+(const ProbZonotope &P, const ProbZonotope &P2) { return P.plus(P2); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The sum of a probabilistic zonotope and a zonotope of means.
ProbZonotope operator+(const ProbZonotope &P, const Zonotope &Z) { return P.plus(Z); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The sum of a zonotope of means and a probabilistic zonotope.
ProbZonotope operator+(const Zonotope &Z, const ProbZonotope &P) { return P.plus(Z); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The probabilistic zonotope translated by the point v.
ProbZonotope operator+(const ProbZonotope &P, const Tensor &v) { return P.plus(v); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The point v plus the probabilistic zonotope.
ProbZonotope operator+(const Tensor &v, const ProbZonotope &P) { return P.plus(v); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The image M * P under the matrix M.
ProbZonotope operator*(const Tensor &M, const ProbZonotope &P) { return P.linear_map(M); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The image s * P under scaling by the number s: the map by s I.
ProbZonotope operator*(double s, const ProbZonotope &P) {
    return P.linear_map(P.sigma().eye_like() * s);
}


// =======================================  operator<<  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// Prints the block of the probabilistic zonotope (display), plain off a terminal.
std::ostream &operator<<(std::ostream &out, const ProbZonotope &P) {
    write_display(out, P.record());
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
