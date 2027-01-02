// intersect - a zonotope that contains the intersection of two zonotopes
//
// Two boxes (zonotopes with at most one nonzero entry per generator, up to eps) are intersected
// exactly whatever the method. "averaging" weights centers and generators by w_i / sum(w) with
// w_i ~ 1 / trace(G_i G_i') [1]. "conZonotope" intersects the sets exactly as constrained zonotopes
// and encloses the result by the box of its factors in the null space of the constraints
// (ConZonotope::zonotope); it raises Error::empty_set if the sets do not meet and takes no batch.
//
// Syntax:
//           Zres = Z.intersect(Z2);
//           Zres = Z.intersect(Z2, method);
//           Zres = Z.intersect(I, method);
//
// Inputs:
//           Z - a zonotope of dimension n
//           Z2 - a zonotope of dimension n
//           I - an interval of dimension n
//           method - how the intersection is enclosed (optional):
//             "conZonotope" (default)   through a constrained zonotope
//             "averaging"               the weighted average of the zonotopes [1]
//
// Outputs:
//           Zres - the zonotope that contains Z and Z2 (or I) intersected
//
// Guarantee: outer
//
// See also: enclose, interval
//
// References:
//    [1] A. Alanwar, J. J. Rath, H. Said, M. Althoff. "Distributed set-based observers using
//        diffusion strategies", Journal of the Franklin Institute, 2023.

// Authors:       Claude Opus 5.5, Claude Opus 5.6, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Amr Alanwar
// CORA: contSet/@zonotope/and_.m
// CORA: contSet/@zonotope/private/priv_andAveraging.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/methods.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/con_zonotope/private/priv_held.h"
#include "sets/zonotope/private/priv.h"

#include <string>
#include <vector>


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The intersection of two boxes given as zonotopes, as a zonotope.
Zonotope aux_intersect_boxes(const Zonotope &Z1, const Zonotope &Z2) {
    const Interval I1 = Z1.interval(), I2 = Z2.interval();
    const Tensor lower = I1.inf().maximum(I2.inf()), upper = I1.sup().minimum(I2.sup());
    if ((lower - upper).detach().max().item() > resolve_tol({}, Z1.center().dtype())) {
        CORA_FAIL(Error::empty_set, "the boxes do not intersect and CORA.cpp has no empty set yet");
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

/// While the programs are checked, R of single zonotopes only if it is proved to hold their
/// intersection.
Zonotope aux_checked(const Zonotope &R, const Zonotope &Z1, const Zonotope &Z2) {
    if (!linprog_checked() || R.center().ndim() != 1) {
        return R;
    }
    const std::vector<Zonotope> both{Z1, Z2};
    const HostConZonotope H = priv_host_con_zonotope(ZonoBundle(both).con_zonotope());
    // boxes that only touch up to rounding have no common point
    if (priv_is_empty(H)) {
        return R;
    }
    const std::vector<HeldSet> held{HeldSet{H, both}};
    return priv_proved_to_hold(R, held);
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
    return Zonotope(ConZonotope(Z1).intersect(ConZonotope(Z2)));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::intersect are wrong.
void aux_check_inputs(const Zonotope &self, const Zonotope &Z2, const std::string &method) {
    if (!(Z2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the zonotopes differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(Z2.dim()));
    }
    if (!methods::zonotope_intersect().has(method)) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'conZonotope' or 'averaging', got '" + method + "'");
    }
}

/// Raises if the inputs of Zonotope::intersect are wrong.
void aux_check_inputs(const Zonotope &self, const Interval &I, const std::string &method) {
    priv_check_box(self, I, "intersect");
    if (!methods::zonotope_intersect().has(method)) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'conZonotope' or 'averaging', got '" + method + "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope priv_intersect_by(const Zonotope &Z1, const Zonotope &Z2, const std::string &method) {
    // check inputs
    InputChecks checks;

    // 1. intersection by the method
    return aux_checked(aux_intersect(Z1, Z2, method), Z1, Z2);
}


Zonotope Zonotope::intersect(const Zonotope &Z2, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z2, method);
    }

    // 1. intersection by the method; its generators are new factors
    return priv_untied(methods::zonotope_intersect().call(method, *this, Z2),
                       has_ids() || Z2.has_ids());
}

Zonotope Zonotope::intersect(const Interval &I, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I, method);
    }

    // 1. the interval as a zonotope is intersected with this one by the method
    const Zonotope Z2 = I.zonotope();
    return priv_untied(methods::zonotope_intersect().call(method, *this, Z2), has_ids());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
