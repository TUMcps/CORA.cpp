// level_set - the level set of the quadratic form of an ellipsoid
//
// The set {x | (x - q)' Q^-1 (x - q) - 1 <= 0}, exact, for a full-dimensional ellipsoid.
//
// Syntax:
//           LevelSet L = E.level_set();
//           LevelSet L(E);
//
// Inputs:
//           E - ellipsoid of dimension n, single, not empty, with Q positive definite
//
// Outputs:
//           L - the level set with the function (x - q)' Q^-1 (x - q) - 1 and the comparison <=
//
// Guarantee: exact
//
// See also: poly_zonotope, con_poly_zono

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/levelSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/level_set/level_set.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/ellipsoid/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::level_set are wrong.
void aux_check_inputs(const Ellipsoid &self) {
    if (!(!priv_is_empty(self))) {
        CORA_FAIL(Error::empty_set, std::string("the ellipsoid is empty"));
    }
    priv_check_unbatched(self);
    if (!priv_is_full_dim_tolerance(self, self.tol())) {
        CORA_FAIL(Error::degenerate_set,
                  std::string("the level set needs the inverse of the shape matrix"));
    }
}


// Form --------------------------------------------------------------------------------------------

/// The expression (x - c)' W (x - c) - 1 of the states for the inverse shape W and the center c.
tensor::Expr aux_quadratic_form(const Tensor &W, const Tensor &center) {
    const int64_t n = W.shape()[0];
    const std::vector<double> w = W.data(), c = center.data();
    tensor::Expr form(-1.0);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            const tensor::Expr di = tensor::Expr::var(int(i)) - c[std::size_t(i)];
            const tensor::Expr dj = tensor::Expr::var(int(j)) - c[std::size_t(j)];
            form = form + di * dj * w[std::size_t(i * n + j)];
        }
    }
    return form;
}

} // namespace


// ===========================================  MAIN  =========================================== //

LevelSet Ellipsoid::level_set() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the quadratic form of the deviations from the center, with the inverse shape matrix
    const tensor::Expr form = aux_quadratic_form(Q_.inv(), q_);
    // 2. the set
    return LevelSet(form, dim(), CompOp::le);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
