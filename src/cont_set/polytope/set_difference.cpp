// set_difference - the pieces of the difference of two polytopes
//
// For full-dimensional sets, piece i is the part of P that lies beyond row i of S and inside the
// rows before it: {-a_i x <= -b_i, a_j x <= b_j for j < i, rows of P}. The pieces with an interior
// cover the closure of P \ S. The lower-dimensional cases (equalities, affine hulls) are
// Error::not_supported. The empty set minus S is empty, P minus the empty set is P. Not a batch.
//
// Syntax:
//           pieces = P.set_difference(S);
//
// Inputs:
//           P - polytope of dimension n, not a batch
//           S - polytope of dimension n
//
// Outputs:
//           pieces - polytopes whose union is the closure of P \ S (none if S contains P)
//
// See also: Polytope::complement, Polytope::compact, Polytope::intersect

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@polytope/mldivide.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The pieces of the difference: piece i is beyond row i of S, inside rows 0..i-1 of S and the rows
/// of P; the full-dimensional ones.
std::vector<Polytope> aux_pieces(const Polytope::Constraints &C1, const Polytope::Constraints &C2) {
    std::vector<Polytope> pieces;
    for (int64_t i = 0; i < C2.A.shape()[0]; ++i) {
        const Tensor beyond_A = -C2.A.slice(-2, i, i + 1), beyond_b = -C2.b.slice(-1, i, i + 1);
        const Polytope piece(Tensor::concat({beyond_A, C2.A.slice(-2, 0, i), C1.A}, -2),
                             Tensor::concat({beyond_b, C2.b.slice(-1, 0, i), C1.b}, -1));
        if (piece.is_full_dim()) {
            pieces.push_back(piece);
        }
    }
    return pieces;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::set_difference are wrong.
void aux_check_inputs(const Polytope &self, const Polytope &S, const Tensor &A, const Tensor &V) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "set_difference: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
    if (!((self.is_h_rep() ? A : V).ndim() == 2 && (S.is_h_rep() ? S.A() : S.V()).ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("set_difference: it supports single polytopes, not a batch"));
    }
}

/// Fails unless both operands are full-dimensional (the lower-dimensional cases are not
/// ported).
void aux_require_full_dim(const Polytope &P1, const Polytope &P2) {
    if (!(P1.is_full_dim() && P2.is_full_dim())) {
        CORA_FAIL(
            Error::not_supported,
            std::string("set_difference: only full-dimensional operands are supported (CORA's "
                        "lower-dimensional branches are not ported)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Polytope> Polytope::set_difference(const Polytope &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S, A_, V_);
    }

    // 1. the empty set stays empty
    if (priv_polytope_is_empty(*this)) {
        return {empty(dim())};
    }
    // 2. nothing to remove
    if (priv_polytope_is_empty(S)) {
        return {*this};
    }
    // 3. the compact set
    const Polytope P1 = compact("all", numerics::kPolytopeCompact);
    // 4. the compact subtrahend
    const Polytope P2 = S.compact("all", numerics::kPolytopeCompact);
    // 5. only full-dimensional operands
    aux_require_full_dim(P1, P2);
    // 6. one piece beyond each row of the subtrahend
    return aux_pieces(P1.constraints(), P2.constraints());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
