// priv_verify_ra_geometry - sets on the host for reachavoid:zonotope
//
// Containment, intersection and distances of zonotopes, their inner approximations and points to
// the halfspaces of a specification, and the scale of the first error bound. They choose what the
// search refines, never a verdict; apart from the search so that each is tested on its own.
//
// Syntax:
//           d = priv_ra_containment_check_zono(Z, P);
//
// See also: priv_verify_ra_zonotope.cpp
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

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "dynamics/linear_sys/private/priv_verify.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::dynamics {

/// A zonotope c + G [-1,1]^m on the host (G row-major, n x m).
struct ZHost {
    int n = 0, m = 0;
    std::vector<double> c, G;
};

/// A polytope {x | A x <= b} with unit row normals (A row-major, rows x dim), and what is
/// precomputed for specifications: whether it is bounded and its interval hull, and whether it is
/// one halfspace perpendicular to an axis.
struct Poly {
    int rows = 0, dim = 0;
    std::vector<double> A, b;
    std::size_t spec = 0; ///< the specification it comes from
    bool is_bounded = false, fast_inner = false;
    std::vector<double> lo, hi;
};

/// An inner approximation: the Minkowski difference of the zonotope Z and the cross polytope of
/// radius rho (the ball of the 1-norm), {x | x + v in Z for every vertex v = +-rho e_i}.
struct InnerSet {
    ZHost Z;
    double rho = 0;
};

/// The vertices of the cross polytope of radius rho in q dimensions, flattened (2q x q).
std::vector<std::vector<double>> priv_ra_cross_vertices(int q, double rho);

/// Row i of G times the vector of generator factors: sum_j |C_i G_j| is the support value.
double priv_ra_row_abs_sum(const Poly &P, int row, const ZHost &Z);

/// Row i of A times x.
double priv_ra_row_dot(const Poly &P, int row, const std::vector<double> &x);

/// The distance of a zonotope from being inside the polytope: max(-d + C c + sum |C G|), which
/// is <= 0 iff it is contained.
double priv_ra_containment_check_zono(const ZHost &Z, const Poly &P);

/// The distance of the inner set from being inside the polytope: max over the rows of
/// max_{x in R} (C_i x - d_i); NaN if the inner set is empty.
double priv_ra_containment_check_inner(const InnerSet &R, const Poly &P);

/// The 1-norm distance between the inner set and the polytope (0 iff they intersect), by the
/// linear program over the slack a >= |z - x|, the generator factors and the polytope point x;
/// NaN if the inner set is empty.
double priv_ra_intersection_check_inner(const InnerSet &R, const Poly &P);

/// The interval hull of the intersection of a zonotope and a polytope by 2n linear programs
/// over the generator factors; false if they do not intersect.
bool priv_ra_intersection_hull(const ZHost &Z, const Poly &P, std::vector<double> &lo,
                               std::vector<double> &hi);

/// The maximum distance between a zonotope and a polytope that intersect: twice the 2-norm of
/// the radius of the interval hull of their intersection.
double priv_ra_distance_intersection_zono(const ZHost &Z, const Poly &P);

/// A quick hierarchical test whether a zonotope intersects the unsafe set: a separating
/// halfspace, then the interval hulls, then the linear program.
bool priv_ra_intersection_check_fast(const ZHost &Z, const Poly &F);

/// The polytope of the halfspaces of a specification with unit normals (scaling does not change
/// the set), for outputs of dimension p.
Poly priv_ra_polytope(const std::vector<SpecRow> &halfspaces, int64_t p, double sign);

/// The interval hull of the polytope by 2p linear programs; false if it is unbounded.
bool priv_ra_polytope_hull(Poly &P);

/// Whether the point is in the polytope (up to kPolytopeContains).
bool priv_ra_contains(const Poly &P, const std::vector<double> &y);

/// The distance of a point inside P to the nearest of its halfspace boundaries.
double priv_ra_distance_to_boundary(const Poly &P, const std::vector<double> &y);

/// Summed over the coordinates outside [lo, hi]: the bound that p passed minus p (negative above,
/// positive below; 0 inside).
double priv_ra_distance_interval_point(const Poly &P, const std::vector<double> &p);

/// The distance of the point p to the polytope: to the halfspace if only one is violated, to
/// the vertex of the violated halfspaces if there are dim of them, else the 1-norm by a program.
double priv_ra_distance_poly_point(const Poly &P, const std::vector<double> &p);

/// The smallest value of the error scale 10 - 9 t / t_end over the time points.
double priv_ra_scale_min(const std::vector<double> &t);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
