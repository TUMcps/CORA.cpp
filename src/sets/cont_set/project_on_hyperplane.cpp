// project_on_hyperplane - the orthogonal projection of a set onto a hyperplane
//
// The normal and the offset are divided by the length of the normal, then the set is mapped by I -
// u u' and shifted. The image is that of linear_map and translation of the class.
// Error::dimension_mismatch if c is not a vector of dimension n, Error::wrong_value if d is not a
// number or c is the zero vector.
//
//           R = (I - u u') S + (d / |c|) u, u = c / |c|, the hyperplane {x | c'x = d}
//
// Syntax:
//           R = S.project_on_hyperplane(c, d);
//
// Inputs:
//           S - a set of dimension n
//           c - the normal of the hyperplane, nonzero, of any length (..., n)
//           d - the offset of the hyperplane, a number (...)
//
// Outputs:
//           R - the projection of S, in the class of S
//
// See also: linear_map, minus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@contSet/projectOnHyperplane.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_matrix_set.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::project_on_hyperplane are wrong.
void aux_check_inputs(const ContSet &self, const Tensor &c, const Tensor &d) {
    if (priv_is_matrix_set(self)) {
        CORA_FAIL(Error::not_supported, std::string("not for a matrix set"));
    }
    if (!(is_vector(c, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "the normal must be a vector of the set's dimension " +
                                                 std::to_string(self.dim()) + ", got the shape " +
                                                 shape_text(c.shape()));
    }
    if (!(d.numel() == 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the offset must be a number, got the shape " + shape_text(d.shape()));
    }
}

/// Fails if the normal is zero: there is no hyperplane.
void aux_require_normal(const Tensor &length) {
    if (!(length.min().item() > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("the normal must not be zero (no hyperplane)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set ContSet::project_on_hyperplane(const Tensor &normal, const Tensor &d) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, broadcast_operand(normal), d);
    }

    // 1. a normal with the axes of the elements
    const Tensor c = broadcast_operand(normal);

    // 2. the normal as a column, the offset as (..., 1, 1), for the products below
    const Tensor column = c.expand_dims(-1), at = d.reshape({1, 1});
    // 3. length of the normal
    const Tensor length = column.vector_norm(Tensor::Norm::two, -2, true);
    // 4. the normal must not be zero
    aux_require_normal(length);

    // 5. the constraint with a unit normal, as normalizeConstraints
    const Tensor unit = column.divide(length), offset = at.divide(length);
    // 6. the projection matrix
    const Tensor A = unit.eye_like(dim()) - unit.matmul(unit.matrix_transpose());
    // 7. the class checks the rest
    checks.hand_over();

    // 8. the class operation
    return map_of_entries(A)->translate_impl(unit.multiply(offset).squeeze(-1));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
