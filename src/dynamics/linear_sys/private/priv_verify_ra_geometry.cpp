// priv_verify_ra_geometry - sets on the host for reachavoid:zonotope
//
// See also: priv_verify_ra_geometry.h
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.

// Authors:       Claude Opus 5.5
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_verifyRA_zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_verify_ra_geometry.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/linear_sys/private/priv_verify.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// The constraints that tie the generator factors of the vertex copies of an inner set together:
/// the same point x = c - v_k + G a_k for every vertex v_k. Variable block k of the LP starts at
/// offset(k) and has m entries; the rows are appended to Aeq/beq (n_vars wide).
void aux_inner_equalities(const InnerSet &R, const std::vector<std::vector<double>> &V, int n_vars,
                          const std::function<int(int)> &offset, LinProg &lp) {
    const int n = R.Z.n, m = R.Z.m;
    for (std::size_t k = 1; k < V.size(); ++k) {
        for (int r = 0; r < n; ++r) {
            std::vector<double> row(n_vars, 0.0);
            for (int j = 0; j < m; ++j) {
                row[offset(static_cast<int>(k)) + j] = R.Z.G[r * m + j];
                row[offset(0) + j] = -R.Z.G[r * m + j];
            }
            lp.Aeq.insert(lp.Aeq.end(), row.begin(), row.end());
            lp.beq.push_back(V[k][r] - V[0][r]);
        }
    }
}

/// max_{x in R} (C_i x - d_i) of row i by a linear program over the factors of all copies, V the
/// vertices of the ball; none if the inner set is empty.
std::optional<double> aux_row_violation(const InnerSet &R,
                                        const std::vector<std::vector<double>> &V, const Poly &P,
                                        int i) {
    // the point is c - v_0 + G a_0
    const int n = R.Z.n, m = R.Z.m, n_v = static_cast<int>(V.size());
    std::vector<double> c0(n);
    for (int k = 0; k < n; ++k) {
        c0[k] = R.Z.c[k] - V[0][k];
    }
    LinProg lp;
    lp.n = n_v * m;
    lp.f.assign(lp.n, 0.0);
    for (int j = 0; j < m; ++j) {
        double v = 0;
        for (int k = 0; k < n; ++k) {
            v += P.A[i * P.dim + k] * R.Z.G[k * m + j];
        }
        lp.f[j] = -v;
    }
    lp.lb.assign(lp.n, -1.0);
    lp.ub.assign(lp.n, 1.0);
    aux_inner_equalities(R, V, lp.n, [&](int k) { return k * m; }, lp);
    const LinProgResult r = linprog(lp, false);
    if (r.status != LinProgResult::Status::optimal) {
        return std::nullopt;
    }
    return priv_ra_row_dot(P, i, c0) - P.b[i] - r.fval;
}

/// The bounds of the variables of the distance program: the slack a >= 0 of n entries, the factors
/// in the unit box up to x_off, the point x free.
void aux_distance_bounds(int n, int x_off, LinProg &lp) {
    // 1-norm of the slack
    lp.n = x_off + n;
    lp.f.assign(lp.n, 0.0);
    for (int i = 0; i < n; ++i) {
        lp.f[i] = 1.0;
    }
    lp.lb.assign(lp.n, -kInf);
    lp.ub.assign(lp.n, kInf);
    for (int i = 0; i < n; ++i) {
        lp.lb[i] = 0.0;
    }
    for (int i = n; i < x_off; ++i) {
        lp.lb[i] = -1.0, lp.ub[i] = 1.0;
    }
}

/// The rows of the distance program: the polytope contains x, and |c - v_0 + G a_0 - x| <= a for
/// the point of the inner set.
void aux_distance_rows(const InnerSet &R, const std::vector<double> &v0, const Poly &P, int x_off,
                       LinProg &lp) {
    const int n = R.Z.n, m = R.Z.m;
    for (int i = 0; i < P.rows; ++i) {
        std::vector<double> row(lp.n, 0.0);
        for (int k = 0; k < n; ++k) {
            row[x_off + k] = P.A[i * P.dim + k];
        }
        lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
        lp.bineq.push_back(P.b[i]);
    }
    for (int r = 0; r < n; ++r) {
        for (double s : {1.0, -1.0}) {
            std::vector<double> row(lp.n, 0.0);
            row[r] = -1.0;
            for (int j = 0; j < m; ++j) {
                row[n + j] = s * R.Z.G[r * m + j];
            }
            row[x_off + r] = -s;
            lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
            lp.bineq.push_back(-s * (R.Z.c[r] - v0[r]));
        }
    }
}

/// The distance program over n_v copies: variables slack a (n), factors of each copy (n_v m),
/// polytope point x (n); the copies name the same point.
LinProg aux_distance_program(const InnerSet &R, const std::vector<std::vector<double>> &V, int n_v,
                             const Poly &P) {
    const int n = R.Z.n, m = R.Z.m, x_off = n + n_v * m;
    LinProg lp;
    aux_distance_bounds(n, x_off, lp);
    aux_distance_rows(R, V[0], P, x_off, lp);
    if (n_v > 1) {
        aux_inner_equalities(R, V, lp.n, [&](int k) { return n + k * m; }, lp);
    }
    return lp;
}

/// The end of the hull in coordinate d: min of s x_d over the points of base, the lower bound for
/// s = 1, the upper one for s = -1; none if there is no point.
std::optional<double> aux_hull_end(LinProg lp, const ZHost &Z, int d, double s) {
    lp.f.assign(Z.m, 0.0);
    for (int j = 0; j < Z.m; ++j) {
        lp.f[j] = s * Z.G[d * Z.m + j];
    }
    const LinProgResult r = linprog(lp, false);
    if (r.status != LinProgResult::Status::optimal) {
        return std::nullopt;
    }
    return s > 0 ? Z.c[d] + r.fval : Z.c[d] - r.fval;
}

/// The points of the polytope as a program with free variables.
LinProg aux_point_program(const Poly &P) {
    LinProg lp;
    lp.n = P.dim;
    lp.Aineq = P.A;
    lp.bineq = P.b;
    lp.lb.assign(P.dim, -kInf);
    lp.ub.assign(P.dim, kInf);
    return lp;
}

/// The programs over the generator factors of Z for its points in the polytope.
LinProg aux_factor_program(const ZHost &Z, const Poly &P) {
    LinProg base;
    base.n = Z.m;
    base.lb.assign(Z.m, -1.0);
    base.ub.assign(Z.m, 1.0);
    for (int i = 0; i < P.rows; ++i) {
        for (int j = 0; j < Z.m; ++j) {
            double v = 0;
            for (int k = 0; k < Z.n; ++k) {
                v += P.A[i * P.dim + k] * Z.G[k * Z.m + j];
            }
            base.Aineq.push_back(v);
        }
        base.bineq.push_back(P.b[i] - priv_ra_row_dot(P, i, Z.c));
    }
    return base;
}

/// Whether a halfspace of F separates the zonotope from it.
bool aux_separated(const ZHost &Z, const Poly &F) {
    for (int i = 0; i < F.rows; ++i) {
        if (priv_ra_row_dot(F, i, Z.c) - priv_ra_row_abs_sum(F, i, Z) - F.b[i] > 0) {
            return true;
        }
    }
    return false;
}

/// Whether the interval hull of the zonotope misses the one of the bounded polytope F.
bool aux_hulls_apart(const ZHost &Z, const Poly &F) {
    for (int d = 0; d < Z.n; ++d) {
        double rad = 0;
        for (int j = 0; j < Z.m; ++j) {
            rad += std::abs(Z.G[d * Z.m + j]);
        }
        if (Z.c[d] - rad > F.hi[d] || Z.c[d] + rad < F.lo[d]) {
            return true;
        }
    }
    return false;
}

/// min of s x_d over the polytope of lp; none if unbounded. Raises for an empty polytope.
std::optional<double> aux_least(LinProg &lp, int d, double s) {
    lp.f.assign(lp.n, 0.0);
    lp.f[d] = s;
    const LinProgResult r = linprog(lp, false);
    if (r.status == LinProgResult::Status::unbounded) {
        return std::nullopt;
    }
    if (r.status == LinProgResult::Status::infeasible) {
        CORA_FAIL(Error::wrong_value, "an unsafe set is empty");
    }
    return r.fval;
}

/// The distance of p to the vertex of the violated halfspaces, dim of them: C_ind v = d_ind by
/// Gauss elimination.
double aux_vertex_distance(const Poly &P, const std::vector<int> &violated,
                           const std::vector<double> &p) {
    const int n = P.dim;
    std::vector<std::vector<double>> M(n, std::vector<double>(n + 1));
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            M[r][c] = P.A[violated[r] * n + c];
        }
        M[r][n] = P.b[violated[r]];
    }
    for (int c = 0; c < n; ++c) {
        int piv = c;
        for (int r = c + 1; r < n; ++r) {
            if (std::abs(M[r][c]) > std::abs(M[piv][c])) {
                piv = r;
            }
        }
        std::swap(M[c], M[piv]);
        for (int r = c + 1; r < n; ++r) {
            const double f = M[r][c] / M[c][c];
            for (int k = c; k <= n; ++k) {
                M[r][k] -= f * M[c][k];
            }
        }
    }
    // back substitution, then the distance to the point p
    std::vector<double> v(n);
    for (int r = n - 1; r >= 0; --r) {
        double s = M[r][n];
        for (int c = r + 1; c < n; ++c) {
            s -= M[r][c] * v[c];
        }
        v[r] = s / M[r][r];
    }
    double s = 0;
    for (int i = 0; i < n; ++i) {
        s += (v[i] - p[i]) * (v[i] - p[i]);
    }
    return std::sqrt(s);
}

/// The 1-norm distance of p to the polytope by a program over x, u and w with x + u - w = p; NaN
/// without one.
double aux_program_distance(const Poly &P, const std::vector<double> &p) {
    const int n = P.dim;
    LinProg lp;
    lp.n = 3 * n;
    lp.f.assign(lp.n, 0.0);
    for (int i = n; i < 3 * n; ++i) {
        lp.f[i] = 1.0;
    }
    lp.lb.assign(lp.n, 0.0);
    for (int i = 0; i < n; ++i) {
        lp.lb[i] = -kInf;
    }
    lp.ub.assign(lp.n, kInf);
    // the rows of the polytope bound x, then x + u - w = p
    for (int i = 0; i < P.rows; ++i) {
        std::vector<double> row(lp.n, 0.0);
        for (int k = 0; k < n; ++k) {
            row[k] = P.A[i * n + k];
        }
        lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
        lp.bineq.push_back(P.b[i]);
    }
    for (int i = 0; i < n; ++i) {
        std::vector<double> row(lp.n, 0.0);
        row[i] = 1.0, row[n + i] = 1.0, row[2 * n + i] = -1.0;
        lp.Aeq.insert(lp.Aeq.end(), row.begin(), row.end());
        lp.beq.push_back(p[i]);
    }
    const LinProgResult r = linprog(lp, false);
    return r.status == LinProgResult::Status::optimal ? r.fval : kNaN;
}

} // namespace


// ===========================================  MAIN  =========================================== //


// Cross polytope and rows -------------------------------------------------------------------------

/// The vertices of the cross polytope of radius rho in q dimensions, flattened (2q x q).
std::vector<std::vector<double>> priv_ra_cross_vertices(int q, double rho) {
    // 1. no vertex yet
    std::vector<std::vector<double>> v;
    // 2. both vertices of every axis
    for (int i = 0; i < q; ++i) {
        for (double s : {1.0, -1.0}) {
            std::vector<double> x(q, 0.0);
            x[i] = s * rho;
            v.push_back(x);
        }
    }
    // 3. 2q vertices
    return v;
}

/// Row i of G times the vector of generator factors: sum_j |C_i G_j| is the support value.
double priv_ra_row_abs_sum(const Poly &P, int row, const ZHost &Z) {
    // 1. the sum over the generators
    double s = 0;
    // 2. the magnitude of the row on each
    for (int j = 0; j < Z.m; ++j) {
        double v = 0;
        for (int k = 0; k < Z.n; ++k) {
            v += P.A[row * P.dim + k] * Z.G[k * Z.m + j];
        }
        s += std::abs(v);
    }
    // 3. the sum
    return s;
}

/// Row i of A times x.
double priv_ra_row_dot(const Poly &P, int row, const std::vector<double> &x) {
    // 1. the sum of the products
    double v = 0;
    // 2. entry by entry
    for (int k = 0; k < P.dim; ++k) {
        v += P.A[row * P.dim + k] * x[k];
    }
    // 3. the product
    return v;
}


// Containment and intersection --------------------------------------------------------------------

/// The distance of a zonotope from being inside the polytope: max(-d + C c + sum |C G|), which
/// is <= 0 iff it is contained.
double priv_ra_containment_check_zono(const ZHost &Z, const Poly &P) {
    // 1. no row yet
    double dist = -kInf;
    // 2. the support value of every row beyond its offset
    for (int i = 0; i < P.rows; ++i) {
        dist = std::max(dist, -P.b[i] + priv_ra_row_dot(P, i, Z.c) + priv_ra_row_abs_sum(P, i, Z));
    }
    // 3. the largest
    return dist;
}

/// The distance of the inner set from being inside the polytope: max over the rows of
/// max_{x in R} (C_i x - d_i); NaN if the inner set is empty.
double priv_ra_containment_check_inner(const InnerSet &R, const Poly &P) {
    // 1. the vertices of the ball, without a ball one copy of the zonotope
    std::vector<std::vector<double>> V = priv_ra_cross_vertices(R.Z.n, R.rho);
    V.resize(R.rho <= 0 ? 1 : V.size());
    // 2. no row yet
    double dist = -kInf;
    // 3. a linear program per row, the largest violation
    for (int i = 0; i < P.rows; ++i) {
        const std::optional<double> violation = aux_row_violation(R, V, P, i);
        if (!violation) {
            return kNaN;
        }
        dist = std::max(dist, *violation);
    }
    // 4. the largest violation
    return dist;
}

/// The 1-norm distance between the inner set and the polytope (0 iff they intersect), by the
/// linear program over the slack a >= |z - x|, the generator factors and the polytope point x;
/// NaN if the inner set is empty.
double priv_ra_intersection_check_inner(const InnerSet &R, const Poly &P) {
    // 1. the vertices of the ball, one copy of the zonotope without a ball
    const std::vector<std::vector<double>> V = priv_ra_cross_vertices(R.Z.n, R.rho);
    const int n_v = R.rho > 0 ? static_cast<int>(V.size()) : 1;
    // 2. the program and its solution
    const LinProgResult r = linprog(aux_distance_program(R, V, n_v, P), false);
    // 3. the distance, NaN for an empty inner set
    return r.status == LinProgResult::Status::optimal ? r.fval : kNaN;
}

/// The interval hull of the intersection of a zonotope and a polytope by 2n linear programs
/// over the generator factors; false if they do not intersect.
bool priv_ra_intersection_hull(const ZHost &Z, const Poly &P, std::vector<double> &lo,
                               std::vector<double> &hi) {
    // 1. the programs over the generator factors
    const LinProg base = aux_factor_program(Z, P);
    // 2. the bounds of the hull
    lo.assign(Z.n, 0.0);
    hi.assign(Z.n, 0.0);
    // 3. a linear program per direction and sign, false if they do not intersect
    for (int d = 0; d < Z.n; ++d) {
        for (double s : {1.0, -1.0}) {
            const std::optional<double> end = aux_hull_end(base, Z, d, s);
            if (!end) {
                return false;
            }
            (s > 0 ? lo[d] : hi[d]) = *end;
        }
    }
    // 4. they intersect
    return true;
}

/// The maximum distance between a zonotope and a polytope that intersect: twice the 2-norm of
/// the radius of the interval hull of their intersection.
double priv_ra_distance_intersection_zono(const ZHost &Z, const Poly &P) {
    // 1. the hull of the intersection
    std::vector<double> lo, hi;
    // 2. none without one
    if (!priv_ra_intersection_hull(Z, P, lo, hi)) {
        return kNaN;
    }
    // 3. the squared radius
    double s = 0;
    // 4. summed over the axes
    for (int i = 0; i < Z.n; ++i) {
        s += 0.25 * (hi[i] - lo[i]) * (hi[i] - lo[i]);
    }
    // 5. twice its norm
    return 2 * std::sqrt(s);
}

/// A quick hierarchical test whether a zonotope intersects the unsafe set: a separating
/// halfspace, then the interval hulls, then the linear program.
bool priv_ra_intersection_check_fast(const ZHost &Z, const Poly &F) {
    // 1. a row that separates, or the hulls of a bounded polytope apart
    if (aux_separated(Z, F) || (F.is_bounded && aux_hulls_apart(Z, F))) {
        return false;
    }
    // 2. the linear program: distance 0 up to the solver's accuracy
    return priv_ra_intersection_check_inner({Z, 0.0}, F) <= numerics::kLpDistanceZero;
}


// Specifications ----------------------------------------------------------------------------------

/// The polytope of the halfspaces of a specification with unit normals (scaling does not change
/// the set), for outputs of dimension p.
Poly priv_ra_polytope(const std::vector<SpecRow> &halfspaces, int64_t p, double sign) {
    // 1. the dimension of the outputs
    Poly P;
    P.dim = static_cast<int>(p);
    // 2. every halfspace with a unit normal
    for (const SpecRow &h : halfspaces) {
        const std::vector<double> &a = h.a; // a nonzero row of p entries (checked by verify)
        double norm = 0;
        for (double v : a) {
            norm += v * v;
        }
        norm = std::sqrt(norm);
        for (double v : a) {
            P.A.push_back(sign * v / norm);
        }
        P.b.push_back(sign * h.b / norm);
        ++P.rows;
    }
    // 3. the polytope
    return P;
}

/// The interval hull of the polytope by 2p linear programs; false if it is unbounded.
bool priv_ra_polytope_hull(Poly &P) {
    // 1. a program over the points of the polytope
    LinProg lp = aux_point_program(P);
    // 2. the bounds
    P.lo.assign(P.dim, 0.0);
    P.hi.assign(P.dim, 0.0);
    // 3. the smallest and largest value of every axis
    for (int d = 0; d < P.dim; ++d) {
        for (double s : {1.0, -1.0}) {
            const std::optional<double> least = aux_least(lp, d, s);
            if (!least) {
                return false;
            }
            (s > 0 ? P.lo[d] : P.hi[d]) = s * *least;
        }
    }
    // 4. bounded
    return true;
}


// Distances of points -----------------------------------------------------------------------------

/// Whether the point is in the polytope (up to kPolytopeContains).
bool priv_ra_contains(const Poly &P, const std::vector<double> &y) {
    // 1. no row is exceeded
    for (int i = 0; i < P.rows; ++i) {
        if (priv_ra_row_dot(P, i, y) > P.b[i] + numerics::kPolytopeContains) {
            return false;
        }
    }
    // 2. every row holds
    return true;
}

/// The distance of a point inside P to the nearest of its halfspace boundaries.
double priv_ra_distance_to_boundary(const Poly &P, const std::vector<double> &y) {
    // 1. no boundary yet
    double est = kInf;
    // 2. the distance to the plane of every row
    for (int r = 0; r < P.rows; ++r) {
        est = std::min(est, std::abs(priv_ra_row_dot(P, r, y) - P.b[r]));
    }
    // 3. the nearest
    return est;
}

/// Summed over the coordinates outside [lo, hi]: the bound that p passed minus p (negative above,
/// positive below; 0 inside).
double priv_ra_distance_interval_point(const Poly &P, const std::vector<double> &p) {
    // 1. no axis yet
    double d = 0;
    // 2. the passed bound minus p on every axis outside
    for (int i = 0; i < P.dim; ++i) {
        if (p[i] > P.hi[i]) {
            d += P.hi[i] - p[i];
        } else if (p[i] < P.lo[i]) {
            d += P.lo[i] - p[i];
        }
    }
    // 3. the sum
    return d;
}

/// The distance of the point p to the polytope: to the halfspace if only one is violated, to
/// the vertex of the violated halfspaces if there are dim of them, else the 1-norm by a program.
double priv_ra_distance_poly_point(const Poly &P, const std::vector<double> &p) {
    // 1. no violated row yet
    std::vector<int> violated;
    double offset = 0;
    // 2. the violated rows and by how much
    for (int i = 0; i < P.rows; ++i) {
        const double v = priv_ra_row_dot(P, i, p) - P.b[i];
        if (v > 0) {
            violated.push_back(i);
            offset = v;
        }
    }
    // 3. one: the distance to its plane
    if (violated.size() == 1) {
        return offset;
    }
    // 4. as many as dimensions: the distance to their vertex, else by a program
    return static_cast<int>(violated.size()) == P.dim ? aux_vertex_distance(P, violated, p)
                                                      : aux_program_distance(P, p);
}


// The error scale ---------------------------------------------------------------------------------

/// The smallest value of the error scale 10 - 9 t / t_end over the time points.
double priv_ra_scale_min(const std::vector<double> &t) {
    // 1. no point yet
    double lo = kInf;
    // 2. the scale at every time point
    for (double v : t) {
        lo = std::min(lo, 10 - 9 / t.back() * v);
    }
    // 3. the smallest
    return lo;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
