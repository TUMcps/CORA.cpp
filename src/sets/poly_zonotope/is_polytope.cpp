// is_polytope - whether a polynomial zonotope is a polytope
//
// The dependent part is a polytope if no factor has an exponent above 1 and, at every vertex of
// the points at the corners of the factor box, all other vertices lie in the cone spanned by the
// gradients of the vertex (the normal cone). The cone test is a linear program per pair of
// vertices: the least distance of the other vertex to the cone must vanish. The independent
// generators are not considered. The answer is the solver's up to a distance, not proved; a set
// that is very small or large is tested at the size one, about the origin.
//
// Syntax:
//           res = pZ.is_polytope();
//
// Inputs:
//           pZ - a polynomial zonotope
//
// Outputs:
//           res - true if the dependent part is a polytope, false otherwise (and for a set whose
//             vertices have no normal cone)
//
// See also: polytope, vertices

// Authors:       Claude Sonnet 5.5
// Written:       18-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/isPolytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Vertices ----------------------------------------------------------------------------------------

/// A vertex candidate: the point and the corners of the factor box that map to it.
struct Vertex {
    std::vector<double> point;
    std::vector<std::vector<double>> corners;
};


/// The point of the set at a corner of the factor box (the dependent part).
std::vector<double> aux_point_at(const std::vector<double> &c, const std::vector<double> &G,
                                 const Exponents &E, const std::vector<double> &corner) {
    std::vector<double> x = c;
    const std::size_t n = c.size();
    for (std::size_t j = 0; j < E.size(); ++j) {
        double monomial = 1.0;
        for (std::size_t k = 0; k < corner.size(); ++k) {
            monomial *= std::pow(corner[k], E[j][k]);
        }
        for (std::size_t r = 0; r < n; ++r) {
            x[r] += G[j * n + r] * monomial;
        }
    }
    return x;
}

/// The corners of [-1, 1]^p, and the vertex candidates: the images, equal ones (up to the
/// tolerance, after sorting) joined.
std::vector<Vertex> aux_candidates(const std::vector<double> &c, const std::vector<double> &G,
                                   const Exponents &E, std::size_t p) {
    std::vector<Vertex> all;
    for (std::size_t m = 0; m < (std::size_t(1) << p); ++m) {
        std::vector<double> corner(p);
        for (std::size_t k = 0; k < p; ++k) {
            corner[k] = ((m >> k) & 1U) != 0U ? 1.0 : -1.0;
        }
        all.push_back({aux_point_at(c, G, E, corner), {corner}});
    }
    std::sort(all.begin(), all.end(),
              [](const Vertex &a, const Vertex &b) { return a.point < b.point; });
    std::vector<Vertex> unique;
    // equal images are joined
    for (const Vertex &v : all) {
        const bool same =
            !unique.empty() &&
            std::inner_product(
                v.point.begin(), v.point.end(), unique.back().point.begin(), true,
                [](bool a, bool b) { return a && b; },
                [](double a, double b) { return std::abs(a - b) < numerics::kVertexMatch; });
        if (same) {
            unique.back().corners.push_back(v.corners[0]);
        } else {
            unique.push_back(v);
        }
    }
    return unique;
}

/// The vertices among the candidates that are extreme points of their hull.
std::vector<Vertex> aux_extreme(const std::vector<Vertex> &candidates, const Tensor &like) {
    const int64_t n = int64_t(candidates[0].point.size());
    std::vector<double> flat;
    for (const Vertex &v : candidates) {
        flat.insert(flat.end(), v.point.begin(), v.point.end());
    }
    const Tensor hull =
        Polytope::enclose_points(Tensor::like(like, flat, {int64_t(candidates.size()), n}))
            .vertices();
    const std::vector<double> H = hull.data();
    std::vector<Vertex> out;
    for (const Vertex &v : candidates) {
        for (std::size_t i = 0; i < H.size() / std::size_t(n); ++i) {
            double dist = 0.0;
            for (int64_t r = 0; r < n; ++r) {
                dist = std::max(dist, std::abs(H[i * std::size_t(n) + std::size_t(r)] -
                                               v.point[std::size_t(r)]));
            }
            if (dist < numerics::kHullMatch) {
                out.push_back(v);
                break;
            }
        }
    }
    return out;
}


// Cones -------------------------------------------------------------------------------------------

/// The generators of the normal cone of a vertex (columns of an (n, m) matrix, as m vectors): for
/// every corner and factor the gradient of the polynomial, signed by the side of the factor.
std::vector<std::vector<double>> aux_normal_cone(const std::vector<double> &G, const Exponents &E,
                                                 std::size_t n, const Vertex &v) {
    // one generator per corner and factor
    std::vector<std::vector<double>> cone;
    for (const std::vector<double> &corner : v.corners) {
        for (std::size_t i = 0; i < corner.size(); ++i) {
            std::vector<double> N(n, 0.0);
            for (std::size_t j = 0; j < E.size(); ++j) {
                if (E[j][i] <= 0) {
                    continue;
                }
                double monomial = 1.0;
                for (std::size_t k = 0; k < corner.size(); ++k) {
                    monomial *= std::pow(corner[k], E[j][k]);
                }
                monomial /= std::pow(corner[i], E[j][i]);
                for (std::size_t r = 0; r < n; ++r) {
                    N[r] += G[j * n + r] * monomial;
                }
            }
            double mass = 0.0;
            for (double &x : N) {
                x *= -(corner[i] > 0 ? 1.0 : (corner[i] < 0 ? -1.0 : 0.0));
                mass += std::abs(x);
            }
            if (mass > machine_eps()) {
                cone.push_back(N);
            }
        }
    }
    // the gradient of the factor, signed by its side
    return cone;
}

/// Whether the vector d lies in the cone of the columns: the least distance (in the 1-norm) of d to
/// the cone vanishes.
bool aux_in_cone(const std::vector<std::vector<double>> &cone, const std::vector<double> &d) {
    const std::size_t n = d.size(), m = cone.size();
    LinProg lp;
    lp.n = int(m + n);
    lp.f.assign(m + n, 0.0);
    std::fill(lp.f.begin() + std::ptrdiff_t(m), lp.f.end(), 1.0);
    // N lambda - s <= d and -N lambda - s <= -d
    for (const double sign : {1.0, -1.0}) {
        for (std::size_t r = 0; r < n; ++r) {
            std::vector<double> row(m + n, 0.0);
            for (std::size_t k = 0; k < m; ++k) {
                row[k] = sign * cone[k][r];
            }
            row[m + r] = -1.0;
            lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
            lp.bineq.push_back(sign * d[r]);
        }
    }
    lp.lb.assign(m + n, 0.0);
    const LinProgResult res = linprog(lp);
    if (res.status != LinProgResult::Status::optimal) {
        return false;
    }
    return std::all_of(res.x.begin() + std::ptrdiff_t(m), res.x.end(),
                       [](double s) { return s < numerics::kConeDistance; });
}


// Steps -------------------------------------------------------------------------------------------

/// Whether a factor has an exponent above one.
bool aux_has_curved_exponent(const Exponents &E) {
    return std::any_of(E.begin(), E.end(), [](const std::vector<int> &e) {
        return std::any_of(e.begin(), e.end(), [](int x) { return x >= 2; });
    });
}

/// The center and the generators of the set to test: the given ones, or, if the largest entry of
/// the generators is outside [2^-10, 2^10], the generators times a power of two about the origin,
/// which is a polytope exactly if the set is.
void aux_to_size_one(std::vector<double> &c, std::vector<double> &G) {
    double largest = 0;
    for (const double g : G) {
        largest = std::max(largest, std::abs(g));
    }
    if (!(largest > 0) || !std::isfinite(largest) || (largest >= 0x1p-10 && largest <= 0x1p10)) {
        return;
    }
    const int e = -std::ilogb(largest);
    for (double &g : G) {
        g = std::ldexp(g, e);
    }
    std::fill(c.begin(), c.end(), 0.0);
}

/// Whether every vertex sees all others in its normal cone.
bool aux_all_in_cones(const std::vector<Vertex> &V, const std::vector<double> &G,
                      const Exponents &E, std::size_t n) {
    return std::all_of(V.begin(), V.end(), [&](const Vertex &v) {
        const std::vector<std::vector<double>> cone = aux_normal_cone(G, E, n, v);
        return std::all_of(V.begin(), V.end(), [&](const Vertex &w) {
            if (&w == &v) {
                return true;
            }
            std::vector<double> d(n);
            for (std::size_t r = 0; r < n; ++r) {
                d[r] = w.point[r] - v.point[r];
            }
            return aux_in_cone(cone, d);
        });
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS bool PolyZonotope::is_polytope() const {
    // check inputs
    InputChecks checks;

    // 1. a factor with an exponent above one gives curved boundaries
    if (aux_has_curved_exponent(E_)) {
        return false;
    }
    // 2. the set brought to the size one
    std::vector<double> c = c_.data(), G = G_.data();
    aux_to_size_one(c, G);
    // 3. the vertices: the images of the corners of the factor box that are extreme points
    const std::vector<Vertex> V = aux_extreme(aux_candidates(c, G, E_, id_.size()), c_);
    // 4. every other vertex is in the normal cone of each vertex
    return aux_all_in_cones(V, G, E_, std::size_t(dim()));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
