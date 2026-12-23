// volume - the volume of a polytope
//
// The volume is Inf if the set is unbounded and 0 if it is empty or flat. Else it is the sum of the
// pyramids over the facets from the mean of the vertices,
//
//           volume = sum_i (distance_i / n) area_i
//
// where the area of a facet is the volume of its vertices in the hyperplane, by the same rule one
// dimension lower. Not a batch.
//
// Syntax:
//           v = P.volume();
//
// Inputs:
//           P - polytope of dimension n, not a batch
//
// Outputs:
//           v - the n-dimensional volume
//
// See also: Polytope::is_bounded, Polytope::is_full_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/volume_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/polytope/polytope.h"
#include "global/gram_schmidt.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The k-dimensional volume of the hull of full-dimensional points (rows of k numbers).
double aux_hull_volume(const Tensor &like, const Rows &points, int64_t k) {
    if (k == 1) {
        double lo = points[0][0], hi = points[0][0];
        for (const Row &p : points) {
            lo = std::min(lo, p[0]);
            hi = std::max(hi, p[0]);
        }
        return hi - lo;
    }
    const HostH F = priv_constraints_of_points(like, points, k);
    if (!F.Ae.empty() || F.A.empty()) {
        return 0.0;
    }
    Row center(std::size_t(k), 0.0);
    for (const Row &p : points) {
        for (std::size_t i = 0; i < center.size(); ++i) {
            center[i] += p[i] / double(points.size());
        }
    }
    double volume = 0.0;
    for (std::size_t i = 0; i < F.A.size(); ++i) {
        // the vertices on the facet, in coordinates of its hyperplane
        const Rows frame = gram_schmidt(F.A[i]);
        const Rows basis(frame.begin() + 1, frame.end());
        Rows facet;
        for (const Row &p : points) {
            if (!within_tol(priv_dot(F.A[i], p), F.b[i], numerics::kPolytopeFacet)) {
                continue;
            }
            Row q;
            for (const Row &u : basis) {
                q.push_back(priv_dot(u, p));
            }
            facet.push_back(q);
        }
        if (facet.size() < std::size_t(k)) {
            continue;
        }
        const double height = F.b[i] - priv_dot(F.A[i], center);
        volume += height * aux_hull_volume(like, facet, k - 1) / double(k);
    }
    return volume;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::volume are wrong.
void aux_check_inputs(const Tensor &like) {
    if (!(like.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single polytope, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

double Polytope::volume() const {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(is_h_rep() ? A_ : V_);
    }

    // 1. unbounded: infinite
    if (priv_is_fullspace(*this) || !priv_polytope_solver_bounded(*this)) {
        return std::numeric_limits<double>::infinity();
    }
    // 2. no interior: zero
    if (priv_polytope_is_empty(*this) || !priv_polytope_full_dim_tolerance(*this)) {
        return 0.0;
    }
    // 3. the vertices
    const Rows vertices = priv_polytope_vertices(*this);
    // 4. dimension
    const int64_t n = dim();
    // 5. fewer than n + 1 vertices span no volume
    if (int64_t(vertices.size()) <= n) {
        return 0.0;
    }
    // 6. the volume of the hull
    return aux_hull_volume(is_h_rep() ? A_ : V_, vertices, n);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
