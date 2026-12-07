// normalize_constraints - a polytope's halfspaces scaled, as CORA's normalizeConstraints
//
// The same set with its rows scaled: "b" (default; also "be") divides each row by the magnitude of
// its offset so that it becomes +-1 (an equality's 1; rows with offset 0 stay), "A" (also "Ae")
// divides each row by its Euclidean length (rows of length 0 stay). CORA applies every type to the
// inequalities and the equalities. A vertex polytope has no rows (Error::special_error).
//
// Syntax:
//           Pres = P.normalize_constraints();
//           Pres = P.normalize_constraints("A");
//
// Inputs:
//           type - "b" (default), "be", "A" or "Ae"
//
// Outputs:
//           Pres - the polytope with the scaled rows
//
// See also: Polytope::compact, Polytope::constraints

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/normalizeConstraints.m
// CORA: contSet/@polytope/private/priv_normalizeConstraints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows A (..., m, n) divided by the factor (..., m, 1), and the offsets b (..., m) by the
/// same.
std::pair<Tensor, Tensor> aux_scale(const Tensor &A, const Tensor &b, const Tensor &factor) {
    return {A.divide(factor), b.divide(factor.squeeze(-1))};
}

/// The rows scaled by the magnitude of the offset: b = +-1 (CORA scales an equality by its signed
/// offset, so that it becomes 1), rows with offset 0 unchanged.
std::pair<Tensor, Tensor> aux_by_offset(const Tensor &A, const Tensor &b, bool equality) {
    const Tensor zero = b.zeros_like();
    const Tensor nonzero = b.not_equal(zero);
    const Tensor magnitude = equality ? b : b.abs();
    const Tensor factor = Tensor::where(nonzero, magnitude, b.ones_like());
    const Tensor sign = equality
                            ? b.ones_like()
                            : Tensor::where(b.greater(zero), b.ones_like(), b.ones_like() * -1.0);
    return {A.divide(factor.expand_dims(-1)), Tensor::where(nonzero, sign, b)};
}

/// The rows scaled to unit length, rows of length 0 (up to eps) unchanged.
std::pair<Tensor, Tensor> aux_by_length(const Tensor &A, const Tensor &b) {
    const Tensor length = A.vector_norm(Tensor::Norm::two, -1, true);
    const Tensor nonzero = length.greater(length.zeros_like() + machine_eps(A.dtype()));
    return aux_scale(A, b, Tensor::where(nonzero, length, length.ones_like()));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::normalize_constraints are wrong.
void aux_check_inputs(const Polytope &self, const std::string &type) {
    if (!(self.is_h_rep())) {
        CORA_FAIL(Error::special_error,
                  std::string("Halfspace representation not computed... nothing to normalize!"));
    }
    if (!(type == "b" || type == "be" || type == "A" || type == "Ae")) {
        CORA_FAIL(Error::wrong_value,
                  "normalize_constraints: the type must be b, be, A or Ae, got '" + type + "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::normalize_constraints(const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, type);
    }

    // 1. the parts
    Parts parts;
    // 2. emptiness
    parts.empty = empty_;
    // 3. vertices
    parts.V = V_;
    // 4. the offsets
    if (type == "b" || type == "be") {
        std::tie(parts.A, parts.b) = aux_by_offset(A_, b_, false);
        std::tie(parts.Ae, parts.be) = aux_by_offset(Ae_, be_, true);
    } else {
        std::tie(parts.A, parts.b) = aux_by_length(A_, b_);
        std::tie(parts.Ae, parts.be) = aux_by_length(Ae_, be_);
    }
    // 5. the polytope
    return Polytope(std::move(parts));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
