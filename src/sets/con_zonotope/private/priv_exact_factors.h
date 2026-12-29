// priv_exact_factors - the factors of a solver moved onto linear equations, exactly
//
// Shared by the proofs that start from the factors of a solver: points of constrained zonotopes
// and the measurements of a conformance test.
//
// Syntax:
//           ExactVector y = priv_repaired_factors(M, t, noise, x);
//
// See also: priv_exact_factors.cpp, exact_rational

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the declaration of the shared step of the proofs.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/zonotope.h"
#include "global/exact_rational.h"
#include "sets/con_zonotope/private/priv.h"

#include <cstddef>
#include <optional>
#include <vector>

namespace cora::sets {

/// Rationals, one after the other.
using ExactVector = std::vector<ExactRational>;

/// The set over the rationals: the points c + G x of the factors x in the unit box, A x = b.
struct ExactSet {
    std::size_t n = 0, m = 0;
    ExactVector c;
    std::vector<ExactVector> G, A;
    ExactVector b;
};

/// The mean of the factors that minimize and maximize every factor: about the middle of the
/// factors of the set; none if the solver finds none.
std::optional<ExactVector> priv_middle_factors(const HostConZonotope &H);

/// The stored set read exactly.
ExactSet priv_exact_set(const HostConZonotope &H);

/// The members of a bundle as one set: the factors of all, the points of the first, and rows that
/// make the point of every other member the same.
ExactSet priv_exact_set(const std::vector<Zonotope> &members);

/// The factors x moved onto the rows M x = t: those within `noise` of a face of the unit box on it,
/// the others by a solution of what is missing; x on the faces where there is none.
ExactVector priv_repaired_factors(const std::vector<ExactVector> &M, const ExactVector &t,
                                  const ExactRational &noise, ExactVector x);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
