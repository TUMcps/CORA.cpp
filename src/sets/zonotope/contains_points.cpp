// contains_points - whether a zonotope contains points or matrices
//
// Without a tolerance the exact tests of priv_contains_facets decide boxes, and below dimension 4
// (or "exact:polymax") the facets; else, and with a given tol, a point is in Z if the norm of the
// point relative to the center is at most 1 + tol, by certificates and a linear program
// (priv_contains_points), in rounded arithmetic. A matrix zonotope holds the matrices of its shape
// as the stacked points. Not for a batch. Data that is not finite is refused
// (Error::reach_set_explosion). A set in a zonotope is in contains.
//
// Syntax:
//           mask = Z.contains(p);
//           mask = Z.contains(p, method);
//           mask = Z.contains(p, method, tol);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           p - points (..., n), one per row; for a matrix zonotope (r, c) or (N, r, c)
//           method - "exact" (default), "exact:venum", "exact:polymax" or "approx"
//           tol - how far a point may lie outside; optional, default 0
//
// Outputs:
//           mask - one flag per point (...), of the shape of p without its last axis
//
// See also: Zonotope::contains of sets, Interval::contains

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Adrian Kulmburg, Ivan Brkan
// CORA.cpp: coracpp/zonotope/contains_points
// CORA: matrixSet/@matZonotope/contains.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_pointContainment.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_check_finite.h"
#include "sets/zonotope/private/priv.h"
#include "sets/zonotope/private/priv_stacking.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points (n, N) as zonotopes without generators.
std::vector<HostZonotope> aux_host_points(const Tensor &p) {
    const std::vector<double> x = p.data();
    const int64_t n = p.shape()[0], N = p.shape()[1];
    std::vector<HostZonotope> points;
    for (int64_t k = 0; k < N; ++k) {
        HostZonotope point{n, 0, {}, {}};
        for (int64_t i = 0; i < n; ++i) {
            point.c.push_back(x[std::size_t(i * N + k)]);
        }
        points.push_back(std::move(point));
    }
    return points;
}


// Matrices ----------------------------------------------------------------------------------------

/// Whether the matrices M (rows, cols) or (p, rows, cols) are in the matrix zonotope Z: their
/// stacked columns in the stacked zonotope, type "exact" or "approx". One flag per matrix, a 0-d
/// mask for one matrix.
Mask aux_contains_matrices(const Zonotope &Z, const Tensor &M, const std::string &type,
                           double tol) {
    // the points are the stacked matrices, one per row
    const Tensor matrices = M.ndim() == 2 ? M.expand_dims(0) : M;
    const Tensor points = priv_stack_columns(matrices).squeeze(-1);
    const Mask flags = Z.stacked().contains(points, type, tol);
    return M.ndim() == 2 ? Mask(flags.tensor().reshape(Shape{})) : flags;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the zonotope or a point is not finite: a comparison with NaN would answer something.
void aux_check_finite(const Zonotope &Z, const Tensor &p) {
    priv_check_finite(Z);
    if (!priv_all_finite(p)) {
        CORA_FAIL(Error::reach_set_explosion,
                  "the points have NaN or infinite entries, so no test on them has an answer");
    }
}

/// Raises if the points or the method of Zonotope::contains are wrong for the zonotope.
void aux_check_points(const Zonotope &self, const Tensor &p, const std::string &method,
                      const Tol &tol_arg) {
    const Tensor &c = self.center();
    check_tol(tol_arg, c.dtype());
    if (self.elem_rank() == 2) {
        if (!(method == "exact" || method == "approx")) {
            CORA_FAIL(Error::wrong_value,
                      "the type must be 'exact' or 'approx', got '" + method + "'");
        }
        if (!(c.ndim() == 2)) {
            CORA_FAIL(Error::not_supported, std::string("not supported for a batch of sets"));
        }

        // matrices of the shape of the set, one or a list
        const int64_t rows = c.size(-2), cols = c.size(-1);
        if (!((p.ndim() == 2 || p.ndim() == 3) && p.numel() > 0 && p.size(-2) == rows &&
              p.size(-1) == cols)) {
            CORA_FAIL(Error::dimension_mismatch, "the matrices must be (" + std::to_string(rows) +
                                                     ", " + std::to_string(cols) +
                                                     ") or (p, rows, cols), got the shape " +
                                                     shape_text(p.shape()));
        }
        return;
    }
    if (!is_vector(p, self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the points must be (..., " + std::to_string(self.dim()) +
                      "), one per row, got the shape " + shape_text(p.shape()));
    }
    priv_check_contains(c.ndim() != 1, method, true);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask Zonotope::contains(const Tensor &p, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_points(*this, p, method, tol_arg);
    }

    // 1. a NaN or an infinite entry has no answer
    aux_check_finite(*this, p);
    // 2. tolerance: exact unless the caller, or a ToleranceScope, gives one
    const double tol = resolve_tol(tol_arg || current_tolerance() ? tol_arg : Tol(0.0), c_.dtype());
    // 3. matrices in a matrix zonotope: one set, matrices of its shape
    if (elem_rank_ == 2) {
        return aux_contains_matrices(*this, p, method, tol);
    }
    // 4. points of a vector zonotope: rows (..., n), the batch shape of the flags
    Shape batch = p.shape();
    // 5. the point rows without their entries
    batch.pop_back();
    // 6. flags: the points as columns (n, N), at tol 0 by an exact test where there is one
    const Tensor columns = p.reshape({p.numel() / dim(), dim()}).matrix_transpose();
    const std::optional<std::vector<double>> exact =
        tol == 0 ? priv_contains_exactly(*this, aux_host_points(columns), method) : std::nullopt;
    const std::vector<double> flags =
        exact ? *exact : priv_contains_points_rounded(*this, columns, tol);
    // 7. mask
    return Mask(Tensor::like(c_, flags, batch));
}

Mask Zonotope::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
