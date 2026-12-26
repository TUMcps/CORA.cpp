// priv_contains_within - which points lie at most a distance tol from a polytope
//
// For a tol beyond rounding, in the max norm. A point of the polytope is held by the exact test; a
// point outside a halfspace moved out by tol * |a|_1 is refused; what lies between is decided by
// the linear program min t with |p - q| <= t over the points q of the polytope (in either of its
// forms). Without a certificate.
//
// Syntax:
//           Tensor flags = priv_flags_within(C, points, tol);
//           double reach = priv_row_reach(a, tol, x);
//           bool near = priv_point_near_hull(vertices, x, tol);
//           bool near = priv_within_max_norm(A, b, Ae, be, M, p, lower, radius);
//
// Inputs:
//           C - the halfspaces of a single polytope
//           points - (N, n), finite or infinite numbers
//           tol - the distance
//           a - the row of a halfspace (n)
//           x - a point (n)
//           vertices - the vertices of a polytope as rows
//           A - the rows A y <= b of the variables y of the program
//           b - their offsets
//           Ae - the rows Ae y = be
//           be - their offsets
//           M - (n x k): the point of the polytope is M y
//           p - the point (n) that M y should be near
//           lower - the lower bound of every variable y
//           radius - how far the coordinates may lie apart (n), positive
//
// Outputs:
//           flags - per point 1 if a point of the polytope is at most tol away, else 0
//           reach - how far the offset of the row moves
//           near - whether such a point exists
//
// See also: priv_flags_in_halfspaces, priv_point_in_vertices, outside_reach

// Authors:       Claude Sonnet 5.6
// Written:       26-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA moves every halfspace by tol, which near a sharp corner accepts far points

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Programs ----------------------------------------------------------------------------------------

constexpr double kInf = std::numeric_limits<double>::infinity();

/// Appends the row (sign * a, t) to a row-major matrix.
void aux_add(std::vector<double> &flat, const Row &a, double sign, double t) {
    for (const double v : a) {
        flat.push_back(sign * v);
    }
    flat.push_back(t);
}

/// The program min t over (y, t) with the rows of y and -t r / r_max <= M y - p <= t r / r_max.
LinProg aux_max_norm_program(const Rows &A, const Row &b, const Rows &Ae, const Row &be,
                             const Rows &M, const Row &p, double lower, const Row &radius) {
    // the cost t >= 0 behind the variables y >= lower
    const std::size_t k = M.front().size();
    LinProg lp;
    lp.n = int(k + 1);
    lp.f.assign(k + 1, 0.0);
    lp.f[k] = 1.0;
    lp.lb.assign(k + 1, lower);
    lp.lb[k] = 0.0;
    lp.ub.assign(k + 1, kInf);
    // the rows of y
    for (std::size_t i = 0; i < A.size(); ++i) {
        if (b[i] != kInf) { // an offset of +Inf bounds nothing
            aux_add(lp.Aineq, A[i], 1.0, 0.0);
            lp.bineq.push_back(b[i]);
        }
    }
    for (std::size_t i = 0; i < Ae.size(); ++i) {
        aux_add(lp.Aeq, Ae[i], 1.0, 0.0);
        lp.beq.push_back(be[i]);
    }
    // the max norm: t reaches the largest radius
    const double largest = *std::max_element(radius.begin(), radius.end());
    for (std::size_t i = 0; i < M.size(); ++i) {
        aux_add(lp.Aineq, M[i], 1.0, -radius[i] / largest);
        lp.bineq.push_back(p[i]);
        aux_add(lp.Aineq, M[i], -1.0, -radius[i] / largest);
        lp.bineq.push_back(-p[i]);
    }
    return lp;
}


// Points ------------------------------------------------------------------------------------------

/// The offset a x - b of the point x.
double aux_residual(const Row &a, const Row &x, double b) {
    double sum = -b;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * x[i];
    }
    return sum;
}

/// Whether the point x, outside H, is at most tol from it: the program in the offsets r = q - x of
/// a point q of H, A r <= b - A x, after the moved halfspaces did not refuse it.
bool aux_near(const HostH &H, const Row &x, double tol) {
    Row b, be, radius;
    for (std::size_t i = 0; i < H.b.size(); ++i) {
        const double value = aux_residual(H.A[i], x, H.b[i]);
        if (!(value <= priv_row_reach(H.A[i], tol, x))) {
            return false;
        }
        b.push_back(-value);
    }
    for (std::size_t i = 0; i < H.be.size(); ++i) {
        const double value = aux_residual(H.Ae[i], x, H.be[i]);
        if (!(std::abs(value) <= priv_row_reach(H.Ae[i], tol, x))) {
            return false;
        }
        be.push_back(-value);
    }
    Rows identity(x.size(), Row(x.size(), 0.0));
    for (std::size_t i = 0; i < x.size(); ++i) {
        identity[i][i] = 1.0;
        radius.push_back(outside_reach(tol, std::abs(x[i])));
    }
    return priv_within_max_norm(H.A, b, H.Ae, be, identity, Row(x.size(), 0.0), -kInf, radius);
}

} // namespace


// ===========================================  MAIN  =========================================== //

double priv_row_reach(const Row &a, double tol, const Row &x) {
    // 1. rounding only: the offset keeps the tolerance itself
    if (distance_beyond_rounding(tol) == 0) {
        return tol;
    }
    // 2. else a sum
    double reach = 0;
    // 3. of |a_i| r_i over the reach r_i of the coordinates
    for (std::size_t i = 0; i < a.size(); ++i) {
        reach += std::abs(a[i]) * outside_reach(tol, x.empty() ? 0.0 : std::abs(x[i]));
    }
    // 4. the reach of the row
    return reach;
}

bool priv_within_max_norm(const Rows &A, const Row &b, const Rows &Ae, const Row &be, const Rows &M,
                          const Row &p, double lower, const Row &radius) {
    // 1. the program of the max norm
    const LinProg lp = aux_max_norm_program(A, b, Ae, be, M, p, lower, radius);
    // 2. its solution
    const LinProgResult q = linprog(lp, false);
    // 3. t at most the largest radius, up to the rounding of the program
    const double largest = *std::max_element(radius.begin(), radius.end());
    return q.status == LinProgResult::Status::optimal &&
           q.x.back() <= largest * (1 + numerics::kSimplexOptimal);
}

bool priv_point_near_hull(const Rows &vertices, const Row &x, double tol) {
    // 1. only a distance beyond rounding widens the hull
    if (distance_beyond_rounding(tol) == 0 || vertices.empty()) {
        return false;
    }
    // 2. x near V' l with sum l = 1 and l >= 0
    Rows M(x.size(), Row(vertices.size(), 0.0));
    Row radius;
    // 3. the vertices as columns, and the reach per coordinate
    for (std::size_t i = 0; i < x.size(); ++i) {
        radius.push_back(outside_reach(tol, std::abs(x[i])));
        for (std::size_t j = 0; j < vertices.size(); ++j) {
            M[i][j] = vertices[j][i];
        }
    }
    // 4. by the program
    return priv_within_max_norm({}, {}, {Row(vertices.size(), 1.0)}, {1.0}, M, x, 0.0, radius);
}

Tensor priv_flags_within(const Polytope::Constraints &C, const Tensor &points, double tol) {
    // 1. the polytope and the points on the host
    const HostH H = priv_host_h(C);
    const Rows rows = priv_host_points(points.detach());
    // 2. the points held exactly
    std::vector<double> flags = priv_contains_exact(H, rows);
    // 3. the others by the moved halfspaces and the program
    for (std::size_t k = 0; k < rows.size(); ++k) {
        flags[k] = flags[k] != 0 || aux_near(H, rows[k], tol) ? 1.0 : 0.0;
    }
    // 4. the flags
    return Tensor::like(points, flags, Shape{points.size(0)});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
