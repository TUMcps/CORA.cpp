// priv_contains_points - whether a zonotope contains points, by certificates and the LP
//
// A point is in the zonotope iff its norm s w.r.t. the generators (min |beta|_inf with G beta =
// p - c) is at most 1 + tol. A certificate in float64 with the margin m = 1e-6 settles most points:
//   inside   beta with G beta = x and |beta|_inf plus the rounding over sigma_min(G) at most 1 - m
//   outside  h with h'x > (1 + tol + m) |G'h|_1, the weak duality: s >= h'x / |G'h|_1
// With a tolerance a point left open is decided by a linear program, numerically and not proven. At
// tol 0 it needs a proof: the exact facets where they are few, else the beta of the program as a
// witness in directed rounding, which fails on the boundary. The certificates take h from the facet
// normals (dimension up to 8, at most 300 facets), else beta and h from alternating projections
// between {G beta = x} and the box [-0.9, 0.9]^m.
//
// Syntax:
//           std::vector<double> flags = priv_contains_points(Z, p, tol);
//
// Inputs:
//           Z - a single zonotope without zero generators whose generators span the space
//           p - points as columns (n, N)
//           tol - how far a point may lie outside, absolute in the norm
//
// Outputs:
//           flags - 1 where Z contains the point, else 0, one per column
//
// See also: Zonotope::contains, priv_contains_certificates, priv_zonotope_norm
//
// References:
//    [1] A. Kulmburg, M. Althoff. "On the co-NP-completeness of the zonotope containment problem",
//        European Journal of Control, 2021.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       09-December-2026
// Last update:   26-December-2026
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_pointContainment.m
// CORA.cpp only: CORA's contains_ solves a linear program for every point

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr DType kDouble =
    DType::float64;                 // NOLINT(backend): the certificates are computed in float64
constexpr double kShrink = 0.9;     ///< half-width of the box of the projections
constexpr int kIterations = 60;     ///< projection steps before the program takes over
constexpr int kCheckEvery = 4;      ///< steps between two certificate checks
constexpr int64_t kMaxFacets = 300; ///< C(m, n-1) up to which the facets are used
constexpr int64_t kMaxFacetDim = 8; ///< the dimension up to which the facets are used
constexpr int64_t kChunk = 2048;    ///< points per matrix product, to bound the memory
constexpr int8_t kOutside = 0, kInside = 1, kOpen = -1;

/// G = U diag(S) V' (thin), with the inverse singular values as a column and the extremes.
struct Frame {
    Tensor G, U, V, Vt, Sinv;
    double smin = 0, smax = 0;
};

/// C(m, k), stopped once it is above kMaxFacets.
int64_t aux_binomial(int64_t m, int64_t k) {
    k = std::min(k, m - k);
    int64_t c = 1;
    for (int64_t i = 0; i < k && c <= kMaxFacets; ++i) {
        c = c * (m - i) / (i + 1);
    }
    return c;
}

/// Whether the facets of Z are few enough to be taken one by one.
bool aux_few_facets(int64_t n, int64_t m) {
    return n <= kMaxFacetDim && aux_binomial(m, n - 1) <= kMaxFacets;
}

/// The thin SVD of the generators G (n, m) with n <= m.
Frame aux_frame(const Tensor &G) {
    const auto svd = G.svd();
    const std::vector<double> s = svd[1].data();
    return {G, svd[0], svd[2], svd[2].matrix_transpose(), 1.0 / svd[1], s.back(), s.front()};
}

/// The columns that the status leaves open, as indices.
std::vector<int64_t> aux_open(const std::vector<int8_t> &status) {
    std::vector<int64_t> open;
    for (std::size_t k = 0; k < status.size(); ++k) {
        if (status[k] == kOpen) {
            open.push_back(int64_t(k));
        }
    }
    return open;
}

/// The 2-norm of each column of t (rows, N).
std::vector<double> aux_column_norms(const Tensor &t) { return t.square().sum(0).sqrt().data(); }


// Facets ------------------------------------------------------------------------------------------

/// The status of each column of x by the facets: s is the largest |h'x| / |G'h|_1 over the unit
/// normals h, a lower bound for each h. "Inside" takes the margin 1e-3, which absorbs the error of
/// a normal of nearly dependent generators (the condition of G is at most 1e3).
std::vector<int8_t> aux_by_facets(const Frame &F, const Tensor &x, double tol) {
    const int64_t n = F.G.shape()[0];
    const Tensor C =
        priv_zonotope_facet_normals(Zonotope(F.G.zeros_like({n}), F.G.matrix_transpose()));
    const Tensor reach = C.matmul(F.G).abs().sum(1, true);
    const std::vector<double> s = C.matmul(x).abs().divide(reach).max(0).data();
    std::vector<int8_t> status(s.size(), kOpen);
    for (std::size_t k = 0; k < s.size(); ++k) {
        if (s[k] <= 1.0 - numerics::kContainsFacetMargin) {
            status[k] = kInside;
        } else if (s[k] > 1.0 + tol + numerics::kContainsMargin) {
            status[k] = kOutside;
        }
    }
    return status;
}


// Projections -------------------------------------------------------------------------------------

/// Where beta (m, N), a point of {G beta = x} up to rounding, shows s <= 1 - margin: |beta|_inf
/// plus (the residual and its rounding) / sigma_min(G) bounds s, and the margin exceeds tol and
/// the error of the program.
std::vector<bool> aux_inside(const Frame &F, const Tensor &x, const Tensor &beta) {
    const double eps = machine_eps();
    const double m = double(F.G.shape()[1]);
    const std::vector<double> reach = beta.abs().max(0).data();
    const std::vector<double> residual = aux_column_norms(x - F.G.matmul(beta));
    const std::vector<double> xnorm = aux_column_norms(x);
    std::vector<bool> inside(reach.size());
    for (std::size_t k = 0; k < reach.size(); ++k) {
        const double rounding = 64 * m * eps * (F.smax * std::sqrt(m) * reach[k] + xnorm[k]);
        inside[k] = reach[k] + (residual[k] + rounding) / F.smin <= 1.0 - numerics::kContainsMargin;
    }
    return inside;
}

/// Where h = U S^-1 V'd, d = beta - a the part outside the box, shows s > 1 + tol + margin by
/// h'x > (1 + tol + margin) |G'h|_1; h'x within 1e3 of the sum of |h_i x_i| keeps rounding below
/// it.
std::vector<bool> aux_outside(const Frame &F, const Tensor &x, const Tensor &d, double tol) {
    const Tensor h = F.U.matmul(F.Sinv.multiply(F.Vt.matmul(d)));
    const Tensor terms = h.multiply(x);
    const std::vector<double> num = terms.sum(0).data(), mag = terms.abs().sum(0).data();
    const std::vector<double> den = F.G.matrix_transpose().matmul(h).abs().sum(0).data();
    std::vector<bool> outside(num.size());
    for (std::size_t k = 0; k < num.size(); ++k) {
        outside[k] =
            num[k] > (1.0 + tol + numerics::kContainsMargin) * den[k] && mag[k] <= 1e3 * num[k];
    }
    return outside;
}

/// Settles the open points `open` (the columns of x) by the certificates of beta and its clipped
/// copy a, writing the status; returns the points that stay open.
std::vector<int64_t> aux_settle_open(const Frame &F, const Tensor &x, const Tensor &beta,
                                     const Tensor &a, double tol, const std::vector<int64_t> &open,
                                     std::vector<int8_t> &status) {
    const std::vector<bool> inside = aux_inside(F, x, beta);
    const std::vector<bool> outside = aux_outside(F, x, beta - a, tol);
    std::vector<int64_t> still;
    for (std::size_t k = 0; k < open.size(); ++k) {
        if (inside[k]) {
            status[open[k]] = kInside;
        } else if (outside[k]) {
            status[open[k]] = kOutside;
        } else {
            still.push_back(open[k]);
        }
    }
    return still;
}

/// The positions in `open` of the points in `still`, both ascending.
std::vector<int64_t> aux_positions(const std::vector<int64_t> &open,
                                   const std::vector<int64_t> &still) {
    std::vector<int64_t> positions;
    for (std::size_t k = 0, j = 0; k < open.size() && j < still.size(); ++k) {
        if (open[k] == still[j]) {
            positions.push_back(int64_t(k));
            ++j;
        }
    }
    return positions;
}

/// The status of each column of x (n, N) by alternating projections between the affine set
/// {G beta = x} and the box of half-width kShrink: its point beta is an inside certificate when
/// the box meets the set, and the gap to the box gives the outside one.
std::vector<int8_t> aux_by_projection(const Frame &F, const Tensor &x, double tol) {
    std::vector<int8_t> status(std::size_t(x.shape()[1]), kOpen);
    std::vector<int64_t> open = aux_open(status);
    Tensor xo = x, b0 = F.V.matmul(F.Sinv.multiply(F.U.matrix_transpose().matmul(x)));
    Tensor beta = b0;
    for (int it = 0; it <= kIterations && !open.empty(); ++it) {
        Tensor a = beta.clip(-kShrink, kShrink);
        if (it % kCheckEvery == 0 || it == kIterations) {
            // the points that stay open keep their columns
            const std::vector<int64_t> still = aux_settle_open(F, xo, beta, a, tol, open, status);
            const std::vector<int64_t> keep = aux_positions(open, still);
            open = still;
            if (open.empty()) {
                break;
            }
            xo = xo.take(keep, 1);
            b0 = b0.take(keep, 1);
            a = a.take(keep, 1);
        }
        // the projection of the clipped point back onto {G beta = x}
        beta = a - F.V.matmul(F.Vt.matmul(a)) + b0;
    }
    return status;
}


// Program -----------------------------------------------------------------------------------------

/// The open points (columns of p) as zonotopes without generators.
std::vector<HostZonotope> aux_open_points(const Tensor &p, const std::vector<int64_t> &open) {
    const std::vector<double> x = p.data();
    const int64_t n = p.shape()[0], N = p.shape()[1];
    std::vector<HostZonotope> points;
    points.reserve(open.size());
    for (const int64_t k : open) {
        HostZonotope point{n, 0, std::vector<double>(std::size_t(n)), {}};
        for (int64_t i = 0; i < n; ++i) {
            point.c[i] = x[i * N + k];
        }
        points.push_back(std::move(point));
    }
    return points;
}

/// Whether the norm that the program finds for the point (relative to the center of Z) is within
/// 1 + tol; beta are its coefficients.
bool aux_within(const HostZonotope &Z, const HostZonotope &point, double tol,
                std::vector<double> &beta) {
    std::vector<double> shifted(std::size_t(Z.n));
    for (int64_t i = 0; i < Z.n; ++i) {
        shifted[i] = point.c[i] - Z.c[i];
    }
    ZonotopeNorm s = priv_zonotope_norm_minimizer(Z, shifted);
    beta = std::move(s.minimizer);
    return s.value <= 1 || within_tol(s.value, 1, tol);
}

/// Whether the point is proved in Z with the beta of the program as a witness, checked in directed
/// rounding: the program only suggests. False on the boundary.
bool aux_by_witness(const HostZonotope &Z, const HostZonotope &point) {
    std::vector<double> beta;
    return aux_within(Z, point, 0.0, beta) && priv_contains_witness(Z, point, beta);
}

/// The flags of the points p (n, N): the settled ones by the status. With a tolerance the open ones
/// by the program. At tol 0 they need a proof: the exact facets where they are few, else a witness.
std::vector<double> aux_settle(const Zonotope &Z, const Tensor &p,
                               const std::vector<int8_t> &status, double tol) {
    // 1. the settled points
    std::vector<double> flags(status.size(), 0.0);
    for (std::size_t k = 0; k < status.size(); ++k) {
        flags[k] = status[k] == kInside ? 1.0 : 0.0;
    }
    // 2. the open ones
    const std::vector<int64_t> open = aux_open(status);
    if (open.empty()) {
        return flags;
    }
    const HostZonotope H = priv_host_zonotope(Z);
    const std::vector<HostZonotope> points = aux_open_points(p, open);
    // 3. few facets decide exactly
    if (tol == 0 && aux_few_facets(H.n, H.m)) {
        const std::optional<std::vector<double>> exact =
            priv_contains_exactly(Z, points, ContainsRoute::polymax);
        for (std::size_t j = 0; j < open.size(); ++j) {
            flags[open[j]] = (*exact)[j];
        }
        return flags;
    }
    // 4. else each point by the program: with a tolerance its value, without one its witness
    for (std::size_t j = 0; j < open.size(); ++j) {
        std::vector<double> beta;
        const bool in =
            tol > 0 ? aux_within(H, points[j], tol, beta) : aux_by_witness(H, points[j]);
        flags[open[j]] = in ? 1.0 : 0.0;
    }
    return flags;
}


// Certificates ------------------------------------------------------------------------------------

/// The status of each column of x (n, N) by the certificates, a chunk of columns at a time: the
/// facets where there are few and G is well conditioned, else the projections; open for all if G
/// is nearly singular or points are fewer than facets.
std::vector<int8_t> aux_certify(const Tensor &G, const Tensor &x, double tol) {
    const int64_t n = G.shape()[0], m = G.shape()[1], N = x.shape()[1];
    std::vector<int8_t> status(std::size_t(N), kOpen);
    // 1. few facets: computing them pays off from as many points as facets
    const int64_t facet_count = aux_binomial(m, n - 1);
    const bool few = aux_few_facets(n, m);
    if (few && N < facet_count) {
        return status;
    }
    // 2. the decomposition, and which certificate it allows
    const Frame F = aux_frame(G);
    const bool usable = F.smin > numerics::kContainsSpan * F.smax;
    const bool facets = few && F.smax <= 1e3 * F.smin;
    // 3. the points chunk by chunk
    for (int64_t from = 0; usable && from < N; from += kChunk) {
        const Tensor chunk = x.slice(1, from, std::min(from + kChunk, N));
        const std::vector<int8_t> part =
            facets ? aux_by_facets(F, chunk, tol) : aux_by_projection(F, chunk, tol);
        std::copy(part.begin(), part.end(), status.begin() + from);
    }
    return status;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<int8_t> priv_point_certificates(const Zonotope &Z, const Tensor &p, double tol) {
    // 1. the generators as columns (n, m), in float64
    const Tensor G = Z.generators().detach().to(kDouble).matrix_transpose();
    // 2. the points relative to the center (n, N)
    const Tensor c = Z.center().detach().to(kDouble).expand_dims(-1);
    const Tensor x = p.detach().to(kDouble) - c;
    // 3. the certificates (none while the tests switch them off)
    const std::size_t N = std::size_t(x.shape()[1]);
    return priv_contains_certificates() ? aux_certify(G, x, tol) : std::vector<int8_t>(N, kOpen);
}

std::vector<double> priv_contains_points(const Zonotope &Z, const Tensor &p, double tol) {
    // 1. the certificates settle most points
    const std::vector<int8_t> status = priv_point_certificates(Z, p, tol);
    // 2. the program settles the rest
    return aux_settle(Z, p, status, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
