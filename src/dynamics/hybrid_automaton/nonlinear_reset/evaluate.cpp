// evaluate - the image of points or of a set under a nonlinear reset
//
// Points map exactly, f(x, u) one row each; without u the input is 0. A set X maps to a zonotope
// that encloses f(X, U): X as a zonotope (a zonotope, a polynomial zonotope or a bundle as its
// zonotope enclosure, any other set as its box), f linearized at the centers of X and U, and the
// Lagrange remainder of order 2 over the boxes of X and U added: the output set of a discrete-time
// system with f as its output equation (NonlinearSysDT::output_set).
//
// Raises Error::dimension_mismatch if X, U, x or u has another dimension.
//
// Syntax:
//           xplus = reset.evaluate(x);
//           xplus = reset.evaluate(x, u);
//           Xplus = reset.evaluate(X);
//           Xplus = reset.evaluate(X, U);
//
// Inputs:
//           reset - a nonlinear reset from n to q states, with m inputs
//           x - points (..., n)
//           u - inputs (..., m) or one input (m) for all points; optional, default: 0
//           X - a set of dimension n
//           U - a zonotope of dimension m, the input set; optional, default: the input 0
//
// Outputs:
//           xplus - the image points (..., q)
//           Xplus - a zonotope of dimension q that encloses the image of the set
//
// See also: NonlinearReset, NonlinearSysDT::output_set, LinearReset::evaluate

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@nonlinearReset/evaluate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "global/format.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The zonotope of a set: itself, the enclosure of a polynomial zonotope or a bundle, else its box.
Zonotope aux_zonotope(const ContSet &X) {
    if (const auto *Z = dynamic_cast<const Zonotope *>(&X)) {
        return *Z;
    }
    if (const auto *P = dynamic_cast<const PolyZonotope *>(&X)) {
        return Zonotope(*P);
    }
    if (const auto *B = dynamic_cast<const ZonoBundle *>(&X)) {
        return Zonotope(*B);
    }
    return Zonotope(X.interval());
}

/// The input of the system: u, the input 0 of a reset without inputs, or 0 if none is given.
Tensor aux_input(const Tensor &x, const std::optional<Tensor> &u, int64_t m) {
    if (m > 0 && u) {
        return *u;
    }
    return x.zeros_like({std::max<int64_t>(m, 1)});
}

/// The shape of the result: that of the points with q in place of n.
Shape aux_out_shape(const Tensor &x, int64_t q) {
    Shape out;
    for (int64_t i = 0; i + 1 < x.ndim(); ++i) {
        out.push_back(x.shape()[std::size_t(i)]);
    }
    out.push_back(q);
    return out;
}

/// The inputs as rows (P, m), or one for all.
Tensor aux_input_rows(const Tensor &x, const std::optional<Tensor> &u, int64_t m) {
    const Tensor U = aux_input(x, u, m);
    if (U.ndim() > 1) {
        return U.reshape(Shape{U.numel() / U.shape().back(), U.shape().back()});
    }
    return U;
}

/// The input set: U, or the point 0 (the input 0 of a reset without inputs).
Zonotope aux_input_set(const Zonotope &Z, const std::optional<Zonotope> &U, int64_t m) {
    if (m > 0 && U) {
        return *U;
    }
    const Tensor zero = Z.center().zeros_like({std::max<int64_t>(m, 1)});
    return Zonotope(zero, zero.zeros_like({0, std::max<int64_t>(m, 1)}));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the points or the inputs of NonlinearReset::evaluate have another dimension.
void aux_check_points(const Tensor &x, const std::optional<Tensor> &u, int64_t n, int64_t m) {
    if (!(x.defined() && x.ndim() >= 1 && x.shape().back() == n)) {
        CORA_FAIL(Error::dimension_mismatch, "x must be points (..., " + std::to_string(n) +
                                                 "), got the shape " + shape_text(x.shape()));
    }
    if (!(!u || m == 0 || (u->ndim() >= 1 && u->shape().back() == m))) {
        CORA_FAIL(Error::dimension_mismatch, "u must be inputs (..., " + std::to_string(m) +
                                                 "), got the shape " + shape_text(u->shape()));
    }
}

/// Raises if the sets of NonlinearReset::evaluate have another dimension.
void aux_check_sets(const ContSet &X, const std::optional<Zonotope> &U, int64_t n, int64_t m) {
    if (!(X.dim() == n)) {
        CORA_FAIL(Error::dimension_mismatch, "X must have the dimension " + std::to_string(n) +
                                                 ", got " + std::to_string(X.dim()));
    }
    if (!(!U || m == 0 || U->dim() == m)) {
        CORA_FAIL(Error::dimension_mismatch, "U must have the dimension " + std::to_string(m) +
                                                 ", got " + std::to_string(U->dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor NonlinearReset::evaluate(const Tensor &x, const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_points(x, u, n_, m_);
    }

    // 1. the points as rows (P, n), the inputs as rows or one for all
    const Tensor X = x.reshape(Shape{x.numel() / n_, n_});
    const Tensor U = aux_input_rows(x, u, m_);
    // 2. f at every row, back in the shape of the points
    return sys_->output(X, U).reshape(aux_out_shape(x, post_state_dim()));
}

Zonotope NonlinearReset::evaluate(const ContSet &X, const std::optional<Zonotope> &U) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_sets(X, U, n_, m_);
    }

    // 1. the zonotope of the set
    const Zonotope Z = aux_zonotope(X);
    // 2. the input set: U, or the point 0
    const Zonotope Uz = aux_input_set(Z, U, m_);
    // 3. the output set of f: linearization at the centers and the remainder of order 2
    alg::DiscreteLinearization alg;
    alg.tensor_order_output = 2;
    return sys_->output_set(Z, Uz, alg).first;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
