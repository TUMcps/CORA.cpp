// contains - whether a spectrahedral shadow holds points or another set
//
// A point p is held if the program min t with |x - p| <= t over the points x of the set ends at
// t <= max(tol, accuracy of the solver) and it is not held if the dual value shows t > tol;
// else Error::solver_issue. A polytopic set is held if its vertices are ("exact"); "approx" asks
// for the vertices of the box of the set, so that false means: not shown.
//
// Syntax:
//           Mask inside = S.contains(p);
//           Mask inside = S.contains(p, method);
//           Mask inside = S.contains(p, method, tol);
//           bool res = S.contains(S2, method, tol);
//
// Inputs:
//           S - a spectrahedral shadow of dimension n
//           p - points (..., N, n) or one point (n)
//           S2 - a set of dimension n; "exact": an Interval, Zonotope, ConZonotope, ZonoBundle
//             or Polytope
//           method - how S2 is tested; optional:
//             "exact" (default)   by its vertices
//             "approx"            by the vertices of its box
//             "sampling"          for points, the same as "exact"
//           tol - the distance in the infinity norm; optional, default: 0
//
// Outputs:
//           inside - a flag per point (..., N)
//           res - whether S holds S2
//
// See also: spectra_shadow

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The point ---------------------------------------------------------------------------------------

/// Whether the point p (n) is in S.
bool aux_holds(const SpectraShadow &S, const double *p, double tol) {
    const std::vector<double> c = priv_host(S.c()), G = priv_host(S.generators());
    const std::size_t n = c.size(), m = std::size_t(S.num_generators());
    // the variables (beta, t): +-(c + G' beta - p) <= t
    LinProg lp;
    lp.n = int(m + 1);
    lp.f.assign(m + 1, 0.0);
    lp.f[m] = 1.0;
    double size = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        size = std::max(size, std::abs(p[i]));
        for (const double sign : {1.0, -1.0}) {
            for (std::size_t j = 0; j < m; ++j) {
                lp.Aineq.push_back(sign * G[j * n + i]);
            }
            lp.Aineq.push_back(-1.0);
            lp.bineq.push_back(sign * (p[i] - c[i]));
        }
    }
    const ShadowOptimum r = priv_minimize(S.A(), lp);
    // no point at all: the set is empty
    if (r.status != ShadowOptimum::Status::optimal) {
        return false;
    }
    if (r.value <= std::max(tol, numerics::kSemidefAccept * (1.0 + size))) {
        return true;
    }
    if (r.lower > tol) {
        return false;
    }
    CORA_FAIL(Error::solver_issue,
              std::string("the point is too near the boundary for the accuracy of the solver"));
}


/// Whether S holds an unbounded set: the whole space does, a bounded set does not.
bool aux_holds_unbounded(const SpectraShadow &S) {
    if (S.representsa("fullspace")) {
        return true;
    }
    if (S.is_bounded()) {
        return false;
    }
    CORA_FAIL(Error::not_supported,
              std::string("there is no test whether an unbounded shadow holds an unbounded set"));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the method is none of SpectraShadow::contains.
void aux_check_method(const std::string &method, bool points) {
    if (method == "exact" || method == "approx" || (points && method == "sampling")) {
        return;
    }
    if (method == "sampling") {
        CORA_FAIL(Error::not_supported,
                  std::string("the method 'sampling' of CORA holds a set that no sample separates, "
                              "which shows nothing; use 'exact' or 'approx'"));
    }
    CORA_FAIL(Error::wrong_value, "the method must be 'exact' or 'approx', got '" + method + "'");
}

/// Raises if the inputs of SpectraShadow::contains are wrong.
void aux_check_inputs(const Tensor &p, const std::string &method, const Tol &tol, int64_t n) {
    aux_check_method(method, true);
    check_tol(tol, p.dtype());
    if (!(p.ndim() >= 1 && p.shape().back() == n)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the points must have the dimension " + std::to_string(n));
    }
}

/// Raises if the inputs of SpectraShadow::contains with a set are wrong.
void aux_check_inputs(int64_t n, const ContSet &S, const std::string &method, const Tol &tol,
                      const Tensor &like) {
    aux_check_method(method, false);
    check_tol(tol, like.dtype());
    if (S.dim() != n) {
        CORA_FAIL(Error::dimension_mismatch, "the sets have the dimensions " + std::to_string(n) +
                                                 " and " + std::to_string(S.dim()));
    }
}

/// Raises unless the vertices of S decide whether it is held.
void aux_check_polytopic(const ContSet &S) {
    const ClassId id = S.class_id();
    if (id != ClassId::interval && id != ClassId::zonotope && id != ClassId::con_zonotope &&
        id != ClassId::zono_bundle && id != ClassId::polytope) {
        CORA_FAIL(Error::not_supported, "there is no exact test whether a SpectraShadow holds a " +
                                            S.class_name() + "; use the method 'approx'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask SpectraShadow::contains(const Tensor &p, const std::string &method, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p, method, tol, dim());
    }

    // 1. the points one after the other
    const std::vector<double> rows = priv_host(p);
    const std::size_t n = std::size_t(dim());
    // 2. a flag per point, in the shape without the last dimension
    Shape shape = p.shape();
    shape.pop_back();
    std::vector<double> flags;
    // 3. one program each
    for (std::size_t k = 0; n > 0 && k < rows.size() / n; ++k) {
        flags.push_back(aux_holds(*this, &rows[k * n], tol ? *tol : 0.0) ? 1.0 : 0.0);
    }
    // 4. the mask
    return Mask(Tensor::like(p, flags, shape));
}

bool SpectraShadow::contains(const ContSet &S, const std::string &method, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dim(), S, method, tol, c_);
    }

    // 1. the empty set is in every set
    if (S.representsa("emptySet")) {
        return true;
    }
    // 2. the empty shadow
    if (representsa("emptySet")) {
        return false;
    }
    // 3. an unbounded set is in the whole space, and in no bounded set
    if (!S.is_bounded()) {
        return aux_holds_unbounded(*this);
    }
    // 4. the vertices of the set, or of its box
    if (method == "exact") {
        aux_check_polytopic(S);
        return contains(S.vertices(), "exact", tol).all();
    }
    // 5. the points of the box
    return contains(S.interval().vertices(), "exact", tol).all();
}

Mask SpectraShadow::contains_points_impl(const Tensor &p, const std::string &method,
                                         Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
