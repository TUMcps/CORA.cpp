// intersect - a zonotope that contains the intersection of two zonotopes
//
// Two boxes (zonotopes with at most one nonzero entry per generator, up to eps) are intersected
// exactly whatever the method. "averaging" weights centers and generators by w_i / sum(w) with
// w_i ~ 1 / trace(G_i G_i') [1]. "conZonotope" needs a ConZonotope
// and raises not_supported for the other pairs.
//
// Syntax:
//           Zres = Z.intersect(Z2);
//           Zres = Z.intersect(Z2, method);
//           Zres = Z.intersect(I);
//           Zres = Z.intersect(I, method);
//
// Inputs:
//           Z - a zonotope of dimension n
//           Z2 - a zonotope of dimension n
//           I - a box of dimension n
//           method - how the intersection is enclosed:
//             "conZonotope" (default)   through a constrained zonotope
//             "averaging"               the weighted average of the zonotopes [1]
//
// Outputs:
//           Zres - the zonotope that contains Z and Z2 (or I) intersected
//
// See also: enclose, interval
//
// References:
//    [1] A. Alanwar, J. J. Rath, H. Said, M. Althoff. "Distributed set-based observers using
//        diffusion strategies", Journal of the Franklin Institute, 2023.

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Amr Alanwar
// CORA: contSet/@zonotope/and_.m
// CORA: contSet/@zonotope/private/priv_andAveraging.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <string>


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The intersection of two boxes given as zonotopes, as a zonotope.
Zonotope aux_intersect_boxes(const Zonotope &Z1, const Zonotope &Z2) {
    const Interval I1 = Z1.interval(), I2 = Z2.interval();
    const Tensor lower = I1.inf().maximum(I2.inf()), upper = I1.sup().minimum(I2.sup());
    if ((lower - upper).detach().max().item() > resolve_tol({}, Z1.center().dtype())) {
        CORA_FAIL(Error::empty_set,
                  "intersect: the boxes do not intersect and CORA.cpp has no empty set yet");
    }
    return Interval(lower.minimum(upper), lower.maximum(upper)).zonotope();
}

/// The weighted average of the zonotopes: weights proportional to 1 / trace(G G'), summing to 1.
Zonotope aux_average(const Zonotope &Z1, const Zonotope &Z2) {
    const auto trace = [](const Zonotope &Z) {
        return Z.generators().matrix_transpose().matmul(Z.generators()).trace();
    };
    const Tensor t1 = trace(Z1), t2 = trace(Z2);
    const Tensor inverse_sum = (1.0 / t1) + (1.0 / t2);
    const Tensor w1 = 1.0 / t1.multiply(inverse_sum), w2 = 1.0 / t2.multiply(inverse_sum);
    const Tensor total = w1 + w2;
    const Tensor c = w1.multiply(Z1.center().expand_dims(-1))
                         .add(w2.multiply(Z2.center().expand_dims(-1)))
                         .divide(total);
    const Tensor G = Tensor::concat({w1.multiply(Z1.generators().matrix_transpose()),
                                     w2.multiply(Z2.generators().matrix_transpose())},
                                    -1);
    return Zonotope(c.squeeze(-1), ((1.0 / total).multiply(G)).matrix_transpose());
}

/// An enclosure of the intersection of Z1 and Z2: exact for boxes, else by the method.
Zonotope aux_intersect(const Zonotope &Z1, const Zonotope &Z2, const std::string &method) {
    const double tol = resolve_tol({}, Z1.center().dtype());
    if (priv_is_box(Z1, tol) && priv_is_box(Z2, tol)) {
        return aux_intersect_boxes(Z1, Z2);
    }
    if (method == "averaging") {
        return aux_average(Z1, Z2);
    }
    CORA_FAIL(Error::not_supported, "intersect: method 'conZonotope' for zonotopes that are not "
                                    "boxes needs the class ConZonotope, which does not exist yet");
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::intersect are wrong.
void aux_check_inputs(const Zonotope &self, const Zonotope &Z2, const std::string &method) {
    if (!(Z2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "intersect: the zonotopes differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(Z2.dim()));
    }
    if (!(method == "conZonotope" || method == "averaging")) {
        CORA_FAIL(Error::wrong_value,
                  "intersect: the method must be 'conZonotope' or 'averaging', got '" + method +
                      "'");
    }
}

/// Raises if the inputs of Zonotope::intersect are wrong.
void aux_check_inputs(const Zonotope &self, const Interval &I, const std::string &method) {
    priv_check_box(self, I, "intersect");
    if (!(method == "conZonotope" || method == "averaging")) {
        CORA_FAIL(Error::wrong_value,
                  "intersect: the method must be 'conZonotope' or 'averaging', got '" + method +
                      "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::intersect(const Zonotope &Z2, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z2, method);
    }

    // 1. intersection by the method
    return aux_intersect(*this, Z2, method);
}

Zonotope Zonotope::intersect(const Interval &I, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I, method);
    }

    // 1. the box as a zonotope is intersected with this one by the method
    return aux_intersect(*this, I.zonotope(), method);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
