// reduce - fewer generators for a zonotope, by Girard's method
//
// The generators that cost the most to box stay, by the metric ||g||_1 - ||g||_inf (zero on an
// axis-aligned one); the others are replaced by the box that encloses them. The result contains the
// zonotope and has at most order * n generators (n the dimension). A batch reduces member by
// member.
//
// Syntax:
//           Zred = Z.reduce();
//           Zred = Z.reduce(order);
//
// Inputs:
//           Z - a zonotope of dimension n
//           order - the largest number of generators per dimension, at least 1; optional, default 1
//
// Outputs:
//           Zred - a zonotope that contains Z; Z itself if it has few enough generators
//
// See also: interval, plus
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.
//    [2] A.-K. Kopetzki, B. Schurmann, M. Althoff. "Methods for order reduction of zonotopes", CDC
//        2017.
//    [3] C. Combastel. "A state bounding observer based on zonotopes", ECC 2003.
//    [4] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.
//    [5] M. Wetzlinger, A. Kulmburg, M. Althoff. "Adaptive parameter tuning for reachability
//        analysis of nonlinear systems", HSCC 2021.
//    [6] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/reduce.m
// CORA: contSet/@zonotope/private/priv_reduceGirard.m
// CORA: matrixSet/@matZonotope/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce are wrong.
void aux_check_inputs(const Zonotope &self, int order) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "reduce: the zonotope order must be at least 1, got " + std::to_string(order));
    }
    // a matrix zonotope as its stacked matrices, back column by column
    const bool reduced = self.nr_generators() > order * self.dim();
    if (self.elem_rank() == 2 && reduced && self.center().ndim() != 2) {
        CORA_FAIL(Error::not_supported,
                  std::string("reduce: it supports a single set, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, order);
    }

    // 1. dimension, and number of generators
    const int64_t n = dim(), m = nr_generators();
    // 2. few generators: nothing to reduce
    if (m <= order * n) {
        return *this;
    }
    // 3. the longest generators stay and the rest becomes a box
    if (elem_rank_ == 1) {
        return {c_, priv_girard_generators(G_, order * n - n)};
    }
    // 4. a matrix zonotope as its stacked matrices
    const Zonotope Z = stacked().reduce(order);
    // 5. sizes of the matrices
    const int64_t rows = c_.size(-2), cols = c_.size(-1), h = Z.nr_generators();
    // 6. back to matrices, column by column
    return matrix(Z.center().reshape({cols, rows}).matrix_transpose(),
                  Z.generators().reshape({h, cols, rows}).matrix_transpose());
}

Set Zonotope::reduce_impl(int order) const { return reduce(order); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
