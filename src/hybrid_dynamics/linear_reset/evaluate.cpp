// evaluate - the image of a set or of points under a linear reset
//
// A zonotope maps to A X + B U + c, a polynomial zonotope likewise keeping its factors, a zonotope
// bundle to the same map of each of its zonotopes; the input set enters only through B. Points map
// one row each.
//
// Error::not_supported is raised if X is no zonotope, polynomial zonotope or bundle;
// Error::dimension_mismatch if X, U, x or u has another dimension (with input checks on).
//
// Syntax:
//           Xplus = reset.evaluate(X);
//           Xplus = reset.evaluate(X, U);
//           xplus = reset.evaluate(x);
//           xplus = reset.evaluate(x, u);
//
// Inputs:
//           reset - a linear reset from n to q states, with m inputs
//           X - a zonotope, a polynomial zonotope or a zonotope bundle of dimension n
//           U - a zonotope of dimension m, the input set; default: none
//           x - points (..., n)
//           u - inputs (..., m) or one input (m) for all points; default: none
//
// Outputs:
//           Xplus - the image set of dimension q
//           xplus - the image points (..., q)
//
// See also: LinearReset, Transition

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@linearReset/evaluate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/hybrid_dynamics/linear_reset/linear_reset.h"
#include "global/format.h"

#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A X + B U + c of one zonotope (the inputs are valid).
Zonotope aux_image(const LinearReset &reset, const Zonotope &X, const std::optional<Zonotope> &U) {
    Zonotope Y = X.linear_map(reset.A());
    if (reset.B() && U) {
        Y = Y.plus(U->linear_map(*reset.B()));
    }
    if (reset.c()) {
        Y = Y + *reset.c();
    }
    return Y;
}

/// The same for a polynomial zonotope: the map keeps its factors, the input is independent.
PolyZonotope aux_image(const LinearReset &reset, const PolyZonotope &X,
                       const std::optional<Zonotope> &U) {
    PolyZonotope Y = X.linear_map(reset.A());
    if (reset.B() && U) {
        Y = Y.plus(U->linear_map(*reset.B()));
    }
    if (reset.c()) {
        Y = Y.plus(*reset.c());
    }
    return Y;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearReset::evaluate are wrong.
void aux_check_inputs(const LinearReset &self, const ContSet &X, const std::optional<Zonotope> &U,
                      const std::optional<Tensor> &B) {
    // a zonotope or a bundle of the pre-state dimension, and an input set of B's columns
    if (!(X.class_id() == ClassId::zonotope || X.class_id() == ClassId::zono_bundle ||
          X.class_id() == ClassId::poly_zonotope)) {
        CORA_FAIL(Error::not_supported,
                  "evaluate: maps a zonotope, a polynomial zonotope or a zonotope bundle, "
                  "got a " +
                      X.class_name());
    }
    if (!(X.dim() == self.pre_state_dim())) {
        CORA_FAIL(Error::dimension_mismatch, "evaluate: the set has the dimension " +
                                                 std::to_string(X.dim()) + ", the reset maps " +
                                                 std::to_string(self.pre_state_dim()));
    }
    if (!(!U || !B || U->dim() == self.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch, "evaluate: the input set has the dimension " +
                                                 std::to_string(U->dim()) + ", B has " +
                                                 std::to_string(self.input_dim()) + " columns");
    }
}

/// Raises if the inputs of LinearReset::evaluate are wrong.
void aux_check_inputs(const LinearReset &self, const Tensor &x, const std::optional<Tensor> &u,
                      const std::optional<Tensor> &B) {
    // points as rows (..., n), the inputs as rows (..., m) or one input (m) for all points
    if (!(x.ndim() >= 1 && x.shape().back() == self.pre_state_dim())) {
        CORA_FAIL(Error::dimension_mismatch, "evaluate: the points must be rows (..., " +
                                                 std::to_string(self.pre_state_dim()) +
                                                 "), got the shape " + shape_text(x.shape()));
    }
    if (!(!u || !B || (u->ndim() >= 1 && u->shape().back() == self.input_dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "evaluate: the inputs must be rows (..., " +
                                                 std::to_string(self.input_dim()) +
                                                 "), got the shape " + shape_text(u->shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set LinearReset::evaluate(const ContSet &X, const std::optional<Zonotope> &U) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, X, U, B_);
    }

    // 1. a zonotope: its image
    if (X.class_id() == ClassId::zonotope) {
        return aux_image(*this, static_cast<const Zonotope &>(X), U);
    }
    // 2. a polynomial zonotope: its image
    if (X.class_id() == ClassId::poly_zonotope) {
        return aux_image(*this, static_cast<const PolyZonotope &>(X), U);
    }
    // 3. the images of the parts of a bundle
    std::vector<Zonotope> parts;
    // 4. map zonotope by zonotope
    for (const Zonotope &Z : static_cast<const ZonoBundle &>(X).zonotopes()) {
        parts.push_back(aux_image(*this, Z, U));
    }
    // 5. the bundle of the images
    return ZonoBundle(std::move(parts));
}

Tensor LinearReset::evaluate(const Tensor &x, const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x, u, B_);
    }

    // 1. one column per point: A x
    Tensor y = A_.matmul(x.expand_dims(-1)).squeeze(-1);
    // 2. plus the input, B u
    if (B_ && u) {
        y = y + B_->matmul(u->expand_dims(-1)).squeeze(-1);
    }
    // 3. plus the offset c
    if (c_) {
        y = y + *c_;
    }
    // 4. the images
    return y;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
