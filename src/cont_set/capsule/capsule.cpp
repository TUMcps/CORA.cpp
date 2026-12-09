// capsule - the constructors of a capsule, checked
//
//           C = {c + t g + r b | |t| <= 1, |b|_2 <= 1}
//
// A segment from c - g to c + g, thickened by a ball of radius r. All entries are finite, r is
// nonnegative, and they share one batch shape.
//
// Syntax:
//           Capsule C(c);
//           Capsule C(c, g);
//           Capsule C(c, g, r);
//           Capsule C(I);
//           Capsule C(Z);
//           Capsule C = Capsule::empty(n);
//           Capsule C = Capsule::origin(n);
//
// Inputs:
//           c - center (batch..., n)
//           g - generator (batch..., n); default 0
//           r - radius (batch...), nonnegative, or one number for every member; default 0
//           I - an interval of dimension n, not empty
//           Z - a zonotope of dimension n, not a batch
//           n - the dimension
//
// Outputs:
//           C - the capsule with center c, generator g and radius r; the one that contains I or Z;
//             the empty capsule; the capsule {0}
//
// See also: empty, origin, conversions

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   07-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@capsule/capsule.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/empty_mask.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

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


// Checks ------------------------------------------------------------------------------------------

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

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
