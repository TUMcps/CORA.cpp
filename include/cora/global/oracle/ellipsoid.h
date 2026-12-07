// ellipsoid - lean::Ellipsoid, an ellipsoid of exact values, computed by CORALean
//
// Syntax:
//           lean::Ellipsoid E(cora_E);
//           lean::Ellipsoid R = E.cart_prod(p);
//           R.gather();
//
// Operations:
//           one method per `ellipsoid.*` op of the oracle, named as CORA.cpp names CORA's
//           (`cartProd` is cart_prod with a point, `isFullDim` is_full_dim, `isBigger` is_bigger)
//
// Parts:
//           the oracle's set is {Q, q} and the error box E of the sound float operations; at
//           dtype nearest the box is empty
//
// Crossing:
//           nominal() returns Q and q as a cora::sets::Ellipsoid, exactly or throws
//
// See also: lean/con_zonotope.h, lean/request.h, cora/cont_set/ellipsoid/ellipsoid.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"

namespace cora::lean {

class Zonotope;

/// An ellipsoid of exact values, computed by CORALean.
class Ellipsoid {
  public:
    /// An exact ellipsoid (empty error box) in the current dtype.
    Ellipsoid(const cora::sets::Ellipsoid &E);

    /// The dtype of the values.
    const std::string &dtype() const noexcept { return dtype_; }

    /// The ellipsoid of the center q and the shape matrix Q the oracle returns, in CORA.cpp's
    /// layout (a vector center, CORA's empty one as the empty mask); throws if a value is not a
    /// double. The error box is not looked at.
    cora::sets::Ellipsoid nominal() const;

    /// Whether the error box is empty (all zero).
    bool exact() const;


    // Operations ---------------------------------------------------------------------------------

    /// The center q (`ellipsoid.center`), a column.
    Tensor center() const;

    /// Whether Q has full rank (`ellipsoid.isFullDim`, a certificate: true is proved).
    bool is_full_dim() const;

    /// Whether E2 - q2 lies in E - q (`ellipsoid.isBigger`, a certificate: true is proved).
    bool is_bigger(const Ellipsoid &E2) const;

    /// The Cartesian product with the point v (`ellipsoid.cartProd`): exact.
    Ellipsoid cart_prod(const Tensor &v) const;

    /// The ellipsoid that is the origin of R^n (`ellipsoid.origin`): exact.
    static Ellipsoid origin(int64_t n);

    /// The projection onto dims (`ellipsoid.project`), the permutation (`ellipsoid.lift`) and
    /// M E (`ellipsoid.mtimes`).
    Ellipsoid project(const std::vector<int64_t> &dims) const;

    /// The ellipsoid lifted to N dimensions, its coordinates at the positions dims.
    Ellipsoid lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// Always true (`ellipsoid.isBounded`), and the order reduction (`ellipsoid.reduce`), which
    /// returns the ellipsoid itself, as CORA's does.
    bool is_bounded() const;

    /// The ellipsoid reduced to at most the given order of generators.
    Ellipsoid reduce(int order) const;

    /// The image of the ellipsoid under a matrix M.
    Ellipsoid linear_map(const Tensor &M) const;
    /// CORA's M E, Q = M Q M' symmetrized in CORA's order (`ellipsoid.mtimesCora`).
    Ellipsoid linear_map_cora(const Tensor &M) const;

    /// The dimension (`ellipsoid.dim`) and whether an entry is NaN (`ellipsoid.isnan`).
    int64_t dim() const;

    /// Whether the ellipsoid holds a NaN.
    bool isnan() const;

    /// E - p for a point p (`ellipsoid.minkDiff`), and the upper support value along dir,
    /// d'q + sqrt(d'(Q d)) rounded up (`ellipsoid.supportFunc`, k Newton steps).
    Ellipsoid mink_diff(const Tensor &p) const;

    /// The support function of the ellipsoid in the direction dir.
    double support_function(const Tensor &dir, int k = 100) const;

    /// The ellipsoid of the points (n, p), one per column, of CORA's method "cov" at the
    /// rotations T and U (`ellipsoid.enclosePoints`, k Newton steps).
    static Ellipsoid enclose_points(const Tensor &points, const Tensor &T, const Tensor &U,
                                    int k = 100);

    /// Whether the ellipsoids are equal (`ellipsoid.isequal`).
    bool isequal(const Ellipsoid &E2, double tol = 0) const;

    /// Upper bounds of the norm of the points (`ellipsoid.norm`, k Newton steps) and of the
    /// largest semi-axis (`ellipsoid.radius`, p steps).
    double norm(int k = 100) const;

    /// The radius of the ellipsoid.
    double radius(int p = 100) const;

    /// The box q +- sqrt(diag Q), a column box (`ellipsoid.interval`, k Newton steps).
    Interval interval(int k = 20) const;

    /// The parallelotope that holds the ellipsoid (`ellipsoid.zonotope`).
    Zonotope zonotope() const;

    /// The ellipsoid as JSON, the wire format of the oracle.
    Json to_json() const;

    /// The ellipsoid of a JSON value of the wire format of the oracle.
    static Ellipsoid from_json(const std::string &dtype, const Json &j);

  private:
    Ellipsoid(std::string dtype, Json json) : dtype_(std::move(dtype)), json_(std::move(json)) {}

    std::string dtype_;
    Json json_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
