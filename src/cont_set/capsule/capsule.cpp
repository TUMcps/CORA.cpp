// capsule - the constructors of a capsule, checked, as CORA's capsule
//
// All entries are finite, r is nonnegative, and they share one batch shape.
//
// Also the capsules of a box (the segment along a widest edge, the ball over the other half-widths)
// and of a zonotope (its box in the basis of the left singular vectors of [-G, G], rotated back).
//
// Syntax:
//           Capsule C(c, g, r);
//           Capsule C(c, g);
//           Capsule C(c);
//           Capsule C(I);
//           Capsule C(Z);
//
// Inputs:
//           c - center (..., n)
//           g - generator (..., n), default 0
//           r - radius (...) or a number, default 0
//           I - box (..., n)
//           Z - zonotope (n, m), not a batch
//
// Outputs:
//           C - the capsule {x | min_t |x - (c + t g)| <= r, t in [-1, 1]}
//
// See also: empty, origin, Zonotope::Zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@capsule/capsule.m
// CORA: contSet/@interval/capsule.m
// CORA: contSet/@zonotope/capsule.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether every entry of t is finite.
bool aux_finite(const Tensor &t) { return priv_all(t.detach().isfinite()); }

/// The batch shape of a center (..., n): (...), the shape of the radius.
Shape aux_radius_shape(const Tensor &c) {
    std::vector<int64_t> shape = c.shape();
    if (!shape.empty()) {
        shape.pop_back();
    }
    return Shape(shape);
}

/// A tensor of the radius' shape like c, filled with value; none for an undefined c, which the
/// constructor refuses.
Tensor aux_radius_like(const Tensor &c, double value) {
    return c.defined() ? c.full_like(aux_radius_shape(c), value) : Tensor();
}

/// Why the data are no capsule, if they are none.
void aux_check_inputs(const Tensor &c, const Tensor &g, const Tensor &r) {
    const auto wrong_value = [](const std::string &text) {
        CORA_FAIL(Error::wrong_value, "Capsule: " + text);
    };
    if (!c.defined() || !g.defined() || !r.defined()) {
        return wrong_value("the center, the generator and the radius must be tensors");
    }
    // the center and the generator are vectors of at least one entry
    for (const Tensor *vector : {&c, &g}) {
        if (vector->ndim() < 1 || vector->shape().back() < 1) {
            return wrong_value("the center and the generator must be nonempty vectors (..., n), "
                               "got the shape " +
                               shape_text(vector->shape()));
        }
    }
    if (c.shape() != g.shape()) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("Capsule: Dimension of center and generator do "
                              "not match."));
    }
    // one radius per capsule of the batch
    if (r.shape() != aux_radius_shape(c)) {
        return wrong_value("the radius must be a number (...) per capsule, got the shape " +
                           shape_text(r.shape()));
    }
    if (!aux_finite(c) || !aux_finite(g) || !aux_finite(r)) {
        return wrong_value("the entries must be finite");
    }
    if (!priv_all(r.detach().greater_equal(r.zeros_like()))) {
        return wrong_value("the radius must be nonnegative");
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::Capsule are wrong.
void aux_check_inputs(const Interval &I) {
    if (!(!I.is_empty())) {
        CORA_FAIL(Error::empty_set, std::string("Capsule: the box is empty"));
    }
    if (!(I.elem_rank() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("Capsule: the box must be a vector, not an interval matrix"));
    }
}

/// Raises if the inputs of Capsule::Capsule are wrong.
void aux_check_inputs(const Zonotope &Z) {
    if (!(Z.center().ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("Capsule: a zonotope converts one at a time, not as a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Constructors ------------------------------------------------------------------------------------

Capsule::Capsule(Unchecked, const Tensor &c, const Tensor &g, const Tensor &r, EmptyMask empty)
    : ContSet(kClassId, std::move(empty)), c_(c.squeeze(-1)), g_(g.squeeze(-1)),
      r_(r.squeeze(-1).squeeze(-1)) {}

Capsule::Capsule(const Tensor &c, const Tensor &g, Tensor r)
    : ContSet(kClassId), c_(c), g_(g), r_(std::move(r)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c_, g_, r_);
    }
}

Capsule::Capsule(const Tensor &c, const Tensor &g, double r)
    : Capsule(c, g, aux_radius_like(c, r)) {}

Capsule::Capsule(const Tensor &c, const Tensor &g) : Capsule(c, g, 0.0) {}

Capsule::Capsule(const Tensor &c) : Capsule(c, c.defined() ? c.zeros_like() : Tensor(), 0.0) {}


// From the other sets -----------------------------------------------------------------------------

Capsule::Capsule(const Interval &I) : ContSet(kClassId) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(I);
    }

    // 1. half widths of the box, as a column
    const Tensor rad = I.half_width().expand_dims(-1);
    // 2. dimension
    const int64_t n = rad.shape()[rad.ndim() - 2];
    // 3. the first widest edge: one-hot over the rows
    const Tensor widest = rad.argmax(static_cast<int>(rad.ndim()) - 2, true);
    // 4. the axis of the capsule: the widest edge
    const Tensor on_axis = rad.arange_like(n).reshape({n, 1}).equal(widest);
    // 5. the other edges
    const Tensor others =
        rad.multiply(on_axis.multiply(rad.ones_like()).negative().add(rad.ones_like()));
    // 6. center: of the box
    c_ = I.center();
    // 7. generator: along the widest edge
    g_ = rad.multiply(on_axis).squeeze(-1);
    // 8. radius: the norm of the other edges
    r_ = priv_norm(others).squeeze(-1).squeeze(-1);
}

// B' Z, its box as a capsule, rotated back by B; B is orthogonal, so the radius stays
Capsule::Capsule(const Zonotope &Z) : ContSet(kClassId) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Z);
    }

    // 1. dimension
    const int64_t n = Z.dim();
    // 2. generators of the zonotope, transposed
    const Tensor G = Z.generators().matrix_transpose();
    // 3. B: the left singular vectors of [-G, G]
    Tensor B = Tensor::concat({G.negative(), G}, 1).svd()[0];
    // 4. complete B to n columns
    if (B.shape().back() < n) {
        B = Tensor::concat({B, G.eye_like(n)}, 1).qr().first;
    }
    // 5. the box of the rotated zonotope as a capsule
    const Capsule rotated(Z.linear_map(B.matrix_transpose()).interval());
    // 6. center: rotated back
    c_ = B.matmul(rotated.cc()).squeeze(-1);
    // 7. generator: rotated back
    g_ = B.matmul(rotated.gc()).squeeze(-1);
    // 8. radius: unchanged
    r_ = rotated.r_;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
