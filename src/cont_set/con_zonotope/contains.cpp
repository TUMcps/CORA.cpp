// contains - whether a constrained zonotope contains points, a zonotope or a box
//
// A point p lies in the set if (p; b) lies in the zonotope with center (c; 0) and generators (G;
// A), a linear program per point. A zonotope or a box lies in it if its corners (the sign
// combinations of its generators) do, which limits the generators to at most 12. An empty set
// contains no point. tol also decides whether a set that is a single point holds a point. Not a
// batch. Only the verdict is returned, no certificate and no scaling.
//
// Syntax:
//           mask = cz.contains(p);
//           mask = cz.contains(p, method);
//           mask = cz.contains(p, method, tol);
//           res = cz.contains(S);
//           res = cz.contains(S, method);
//           res = cz.contains(S, method, tol);
//           res = cz.contains(I);
//           res = cz.contains(I, method);
//           res = cz.contains(I, method, tol);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           p - points (..., N, n), or one point (n)
//           S - zonotope of dimension n
//           I - box of dimension n
//           method - how containment is decided:
//             "exact" (default)   a linear program per point
//             "exact:venum"       the same as "exact"
//             "exact:polymax", "approx", "approx:st", "sampling", "sampling:primal",
//             "sampling:dual"     Error::not_supported
//           tol - how far a point may lie outside, in the norm of the set; default: the repository
//             tolerance
//
// Outputs:
//           mask - one flag per point (..., N), or one flag (...) for a point (n)
//           res - true if the whole zonotope or box is in the set
//
// See also: is_full_dim, Zonotope::contains
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.
//    [2] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.
//    [3] A. Kulmburg, I. Brkan, M. Althoff. "Search-based and stochastic solutions to the zonotope
//        and ellipsotope containment problems", ECC 2024.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Matthias Althoff, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@conZonotope/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/mask.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "global/blocks.h"
#include "global/format.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the method is refused: an unknown one, or one that is not ported.
void aux_check_method(const std::string &method, const char *operation) {
    const bool exact = method == "exact" || method == "exact:venum";
    const bool known = exact || method == "exact:polymax" || method == "approx" ||
                       method == "approx:st" || method == "sampling" ||
                       method == "sampling:primal" || method == "sampling:dual";
    if (!known) {
        CORA_FAIL(Error::no_specific_alg,
                  std::string(operation) + ": no algorithm '" + method + "' for this set");
    }
    if (!exact) {
        CORA_FAIL(Error::not_supported, std::string(operation) + ": the method '" + method +
                                            "' is not ported; use 'exact'");
    }
}

/// Raises if the call is refused: a batch (a program per set), points of another dimension, or
/// a method.
void aux_check_points(const ConZonotope &cz, const Tensor &p, const std::string &method,
                      const char *operation) {
    if (!is_vector(p, cz.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(operation) + ": " +
                      ("the points must be (..., " + std::to_string(cz.dim()) +
                       "), one per row, got the shape " + shape_text(p.shape())));
    }
    if (cz.c().ndim() != 1) {
        CORA_FAIL(Error::not_supported,
                  std::string(operation) + ": " +
                      (std::string("a linear program per set: it supports a single set, "
                                   "not a batch")));
    }
    aux_check_method(method, operation);
}

/// The same for a zonotope: also, one with more generators than the corners can be tested for.
void aux_check_zonotope(const ConZonotope &cz, const Zonotope &Z, const std::string &method,
                        const char *operation) {
    if (Z.dim() != cz.dim()) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(operation) + ": " +
                      ("the sets differ in dimension, " + std::to_string(cz.dim()) + " and " +
                       std::to_string(Z.dim())));
    }
    if (cz.c().ndim() != 1 || Z.center().ndim() != 1) {
        CORA_FAIL(Error::not_supported,
                  std::string(operation) + ": " +
                      (std::string("a linear program per set: it supports a single set, "
                                   "not a batch")));
    }
    aux_check_method(method, operation);
    if (Z.compact().nr_generators() > Zonotope::kMaxCornerGenerators) {
        CORA_FAIL(Error::not_supported,
                  std::string(operation) + ": " +
                      (std::string("a set of more than 12 generators has too many corners to "
                                   "test one by one")));
    }
}


// Points ------------------------------------------------------------------------------------------

/// The flags (N) of the points of P (n, N) against the single constrained zonotope: the zonotope
/// of the centers and generators extended by the constraints holds the points extended by the
/// offsets.
Tensor aux_flags_points(const ConZonotope &cz, const Tensor &P, double tol) {
    const ConZonotope compacted = priv_compact(cz);
    const int64_t N = P.shape().back(), p = compacted.A().shape()[0];
    const HostConZonotope H = priv_host_con_zonotope(compacted);
    // an empty set holds no point
    if (priv_is_empty(H) || N == 0) {
        return P.full_like(Shape{N}, 0.0);
    }
    // a set that is a point: every point lies within tol of it
    const Interval box = compacted.interval();
    if (within_tol(box.inf(), box.sup(), tol).min().item() == 1.0) {
        const Tensor point = compacted.center().expand_dims(-1);
        return within_tol(P, point.broadcast_to(P.shape()), tol).min(-2);
    }
    const Tensor extended_center = Tensor::concat(
        {compacted.c().expand_dims(-1), zeros_block(compacted.c().expand_dims(-1), p, 1)}, -2);
    const Tensor extended_generators =
        Tensor::concat({compacted.generators().matrix_transpose(), compacted.A()}, -2);
    const Tensor offsets = priv_b_column(compacted).broadcast_to({p, N});
    return Zonotope(extended_center.squeeze(-1), extended_generators.matrix_transpose())
        .contains(Tensor::concat({P, offsets}, -2).matrix_transpose(), "exact", tol)
        .tensor();
}

/// Whether the single constrained zonotope holds every point of P (n, N); no point at all is held.
bool aux_contains_points(const ConZonotope &cz, const Tensor &P, double tol) {
    return Mask(aux_flags_points(cz, P, tol)).all();
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::contains are wrong.
void aux_check_inputs(const ConZonotope &self, const Tol &tol_arg, const Tensor &c, const Tensor &p,
                      const std::string &method) {
    check_tol(tol_arg, c.dtype(), "contains");
    aux_check_points(self, p, method, "contains");
}

/// Raises if the inputs of ConZonotope::contains are wrong.
void aux_check_inputs(const ConZonotope &self, const Tol &tol_arg, const Tensor &c,
                      const Zonotope &S, const std::string &method) {
    check_tol(tol_arg, c.dtype(), "contains");
    aux_check_zonotope(self, S, method, "contains");
}

/// Raises if the inputs of ConZonotope::contains are wrong.
void aux_check_inputs(const ConZonotope &self, const Tol &tol_arg, const Tensor &c,
                      const Interval &I, const std::string &method) {
    check_tol(tol_arg, c.dtype(), "contains");
    if (!(I.elem_rank() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "contains: the interval must be a box with column bounds, got the shape " +
                      shape_text(I.inf().shape()));
    }
    aux_check_zonotope(self, I.zonotope(), method, "contains");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask ConZonotope::contains(const Tensor &p, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, p, method);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());

    // 2. the shape of the flags: that of the points
    Shape batch = p.shape();
    // 3. without the entries of a point
    batch.pop_back();
    // 4. the test runs on columns (n, N)
    const int64_t n = dim();
    // 5. the flags of the points
    const Tensor flags =
        aux_flags_points(*this, p.reshape({p.numel() / n, n}).matrix_transpose(), tol);
    // 6. the mask
    return Mask(flags.reshape(batch));
}

bool ConZonotope::contains(const Zonotope &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, S, method);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());

    // 2. a convex set holds a zonotope exactly if it holds its corners
    return aux_contains_points(*this, S.compact().corners().matrix_transpose(), tol);
}

bool ConZonotope::contains(const Interval &I, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, I, method);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());
    // 2. a box is the zonotope of its axes
    const Zonotope Z = I.zonotope();
    // 3. it holds the corners of the box
    return aux_contains_points(*this, Z.compact().corners().matrix_transpose(), tol);
}

Mask ConZonotope::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
