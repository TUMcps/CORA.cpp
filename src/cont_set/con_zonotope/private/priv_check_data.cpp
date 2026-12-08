// priv_check_data - the check of the data of a constrained zonotope
//
// Error::wrong_input_in_constructor if the parts are no tensors, their shapes do not match, they
// carry different batch shapes, or an entry is not finite.
//
// Syntax:
//           priv_check_data(c, G, A, b);
//
// Inputs:
//           c - center (..., n)
//           G - generators (..., m, n), one per row
//           A - constraint matrix (..., p, m)
//           b - constraint offset (..., p)
//
// See also: priv_check_data.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv_check_data.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include "cont_set/con_zonotope/private/priv_finite.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises Error::wrong_input_in_constructor with the text.
[[noreturn]] void aux_fail(const std::string &text) {
    CORA_FAIL(Error::wrong_input_in_constructor, "ConZonotope: " + text);
}

/// Raises unless the four parts are tensors.
void aux_check_defined(const Tensor &c, const Tensor &G, const Tensor &A, const Tensor &b) {
    if (!c.defined() || !G.defined() || !A.defined() || !b.defined()) {
        aux_fail("the center, the generators and the constraints must be tensors");
    }
}

/// Raises unless the center c is (..., n) and the generator rows G are (..., m, n).
void aux_check_generators(const Tensor &c, const Tensor &G) {
    if (c.ndim() < 1) {
        aux_fail("the center must be a vector (..., n), got the shape " + shape_text(c.shape()));
    }
    // one generator per row: G (..., m, n)
    if (G.ndim() < 2 || G.shape().back() != c.shape().back()) {
        aux_fail("the dimensions of the center and the generator rows do not match: " +
                 shape_text(c.shape()) + " and " + shape_text(G.shape()));
    }
}

/// Raises unless the constraint matrix A is (..., p, m) and the offset b is (..., p).
void aux_check_constraints(const Tensor &G, const Tensor &A, const Tensor &b) {
    if (A.ndim() < 2 || A.shape().back() != G.shape()[G.ndim() - 2]) {
        aux_fail("the dimensions of the generator matrix and the constraint matrix do not "
                 "match: " +
                 shape_text(G.shape()) + " and " + shape_text(A.shape()));
    }
    if (b.ndim() < 1) {
        aux_fail("the constraint offset must be a vector (..., p), got the shape " +
                 shape_text(b.shape()));
    }
    // the constraint matrix and offset agree in rows
    if (b.shape().back() != A.shape()[A.ndim() - 2]) {
        aux_fail("the dimensions of the constraint matrix and the constraint offset do not "
                 "match: " +
                 shape_text(A.shape()) + " and " + shape_text(b.shape()));
    }
}

/// Raises unless the four parts carry one batch shape.
void aux_check_batch(const Tensor &c, const Tensor &G, const Tensor &A, const Tensor &b) {
    const auto batch = [](const Tensor &t, int64_t rank) {
        return std::vector<int64_t>(t.shape().begin(), t.shape().end() - rank);
    };
    if (batch(c, 1) != batch(G, 2) || batch(G, 2) != batch(A, 2) || batch(G, 2) != batch(b, 1)) {
        aux_fail("the center, generators and constraints must have one batch shape");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// Why the data are no constrained zonotope, if they are none.
void priv_check_data(const Tensor &c, const Tensor &G, const Tensor &A, const Tensor &b) {
    // 1. the parts are tensors
    aux_check_defined(c, G, A, b);
    // 2. the center (..., n) and the generator rows (..., m, n) agree
    aux_check_generators(c, G);
    // 3. the constraints A (..., p, m) and b (..., p) agree with the generators and each other
    aux_check_constraints(G, A, b);
    // 4. the four parts carry one batch shape
    aux_check_batch(c, G, A, b);
    // 5. the entries are finite
    if (!priv_finite(c) || !priv_finite(G) || !priv_finite(A) || !priv_finite(b)) {
        aux_fail("the entries must be finite");
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
