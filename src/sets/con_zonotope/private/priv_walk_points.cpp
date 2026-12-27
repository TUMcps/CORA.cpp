// priv_walk_points - uniformly distributed points of a constrained zonotope by a random walk
//
// The boundary along a direction d from a point x is a linear program: the largest t so that x + t
// d = c + G b, A b = b0 and |b| <= 1. The dual variables of the first n rows are a normal of the
// set there. So the walks of priv_uniform_walk need neither facets nor vertices.
//
// Syntax:
//           Tensor P = priv_walk_points(cz, start, type, N, rng);
//
// Inputs:
//           cz - a constrained zonotope of dimension n, not empty and not a batch
//           start - a point of the set (n)
//           type - which walk:
//             "uniform:hitAndRun"      uniform on chords of random directions
//             "uniform:billiardWalk"   paths that the boundary reflects
//             "uniform:ballWalk"       small random steps
//           N - the number of points
//           rng - the random generator
//
// Outputs:
//           P - the points as rows (N, n)
//
// See also: priv_uniform_walk
//
// References: none (those of the walks are in priv_uniform_walk.cpp)

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Severin Prenitzer, Adrian Kulmburg
// CORA: contSet/@conZonotope/randPoint_.m
// CORA: contSet/@zonotope/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_uniform_walk.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The program over (t, b): the largest t with t d - G b = c - x, A b = b0 and |b| <= 1.
LinProg aux_program(const HostConZonotope &H, const std::vector<double> &x,
                    const std::vector<double> &d) {
    const auto n = std::size_t(H.n), m = std::size_t(H.m), p = H.b().size();
    LinProg lp;
    lp.n = int(m) + 1;
    lp.f.assign(m + 1, 0.0);
    lp.f[0] = -1.0;
    lp.lb.assign(m + 1, -1.0);
    lp.ub.assign(m + 1, 1.0);
    lp.lb[0] = 0.0;
    lp.ub[0] = kInf;
    // the point on the ray is c + G b
    for (std::size_t i = 0; i < n; ++i) {
        lp.Aeq.push_back(d[i]);
        for (std::size_t j = 0; j < m; ++j) {
            lp.Aeq.push_back(-H.G[i * m + j]);
        }
        lp.beq.push_back(H.c[i] - x[i]);
    }
    // the factors obey the constraints
    for (std::size_t i = 0; i < p; ++i) {
        lp.Aeq.push_back(0.0);
        for (std::size_t j = 0; j < m; ++j) {
            lp.Aeq.push_back(H.A()[i * m + j]);
        }
        lp.beq.push_back(H.b()[i]);
    }
    return lp;
}

/// The boundary from x along d; no way, if x is outside by rounding.
BoundaryHit aux_boundary(const HostConZonotope &H, const std::vector<double> &x,
                         const std::vector<double> &d) {
    const LinProgResult best = linprog(aux_program(H, x, d), false);
    if (best.status == LinProgResult::Status::infeasible) {
        return {0.0, d};
    }
    if (best.status == LinProgResult::Status::unbounded) {
        return {kInf, d};
    }
    std::vector<double> normal = best.dual_eq;
    normal.resize(std::size_t(H.n));
    return {best.x[0], std::move(normal)};
}

/// The set as a walk sees it: its directions are the axes, or a basis of its span.
WalkBody aux_body(const ConZonotope &cz, const HostConZonotope &H, const Tensor &start) {
    WalkBody body;
    body.start = start.data();
    // the directions as columns
    const auto [full, basis] = cz.is_full_dim_subspace();
    const Tensor X = full ? cz.c().eye_like(H.n) : basis;
    const int64_t k = X.numel() / H.n;
    // the half width along each
    for (int64_t j = 0; j < k; ++j) {
        const Tensor x = X.slice(-1, j, j + 1).squeeze(-1);
        const Tensor width = cz.support_function(x) + cz.support_function(-x);
        body.basis.push_back(x.data());
        body.half_widths.push_back(width.item() / 2);
    }
    body.boundary = [&H](const std::vector<double> &x, const std::vector<double> &d) {
        return aux_boundary(H, x, d);
    };
    return body;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_walk_points(const ConZonotope &cz, const Tensor &start, const std::string &type,
                        int64_t N, Rng &rng) {
    // 1. the set on the host, which the boundary function reads
    const HostConZonotope H = priv_host_con_zonotope(cz);
    // 2. the walk from the start point
    return Tensor::like(cz.c(), priv_uniform_walk(aux_body(cz, H, start), type, N, rng), {N, H.n});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
