// priv_check_data - a helper of the functions of ConZonotope that several files share
//
// See also: priv_check_data.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv_check_data.h"

#include "cont_set/con_zonotope/private/priv.h"
#include "cont_set/con_zonotope/private/priv_finite.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "global/blocks.h"
#include "global/format.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

/// Why the data are no constrained zonotope, if they are none.
void priv_check_data(const Tensor &c, const Tensor &G, const Tensor &A, const Tensor &b) {
    const auto fail = [](const std::string &text) {
        CORA_FAIL(Error::wrong_input_in_constructor, "ConZonotope: " + text);
    };
    if (!c.defined() || !G.defined() || !A.defined() || !b.defined()) {
        return fail("the center, the generators and the constraints must be tensors");
    }
    if (c.ndim() < 1) {
        return fail("the center must be a vector (..., n), got the shape " + shape_text(c.shape()));
    }
    // one generator per row: G (..., m, n)
    if (G.ndim() < 2 || G.shape().back() != c.shape().back()) {
        return fail("the dimensions of the center and the generator rows do not match: " +
                    shape_text(c.shape()) + " and " + shape_text(G.shape()));
    }
    if (A.ndim() < 2 || A.shape().back() != G.shape()[G.ndim() - 2]) {
        return fail("the dimensions of the generator matrix and the constraint matrix do not "
                    "match: " +
                    shape_text(G.shape()) + " and " + shape_text(A.shape()));
    }
    if (b.ndim() < 1) {
        return fail("the constraint offset must be a vector (..., p), got the shape " +
                    shape_text(b.shape()));
    }
    // the constraint matrix and offset agree in rows
    if (b.shape().back() != A.shape()[A.ndim() - 2]) {
        return fail("the dimensions of the constraint matrix and the constraint offset do not "
                    "match: " +
                    shape_text(A.shape()) + " and " + shape_text(b.shape()));
    }
    const auto batch = [](const Tensor &t, int64_t rank) {
        // all four parts carry one batch shape
        return std::vector<int64_t>(t.shape().begin(), t.shape().end() - rank);
    };
    if (batch(c, 1) != batch(G, 2) || batch(G, 2) != batch(A, 2) || batch(G, 2) != batch(b, 1)) {
        return fail("the center, generators and constraints must have one batch shape");
    }
    if (!priv_finite(c) || !priv_finite(G) || !priv_finite(A) || !priv_finite(b)) {
        return fail("the entries must be finite");
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
