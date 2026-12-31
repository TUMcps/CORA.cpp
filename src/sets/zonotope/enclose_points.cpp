// enclose_points - a zonotope that contains a cloud of points
//
// "maiga" takes the best of 100 compressions of the cloud along its principal direction, the one
// with the least trace of G'G [2]; "stursberg" the box around the cloud in the frame of the
// principal axes of its covariance [1]. Given a frame U, the same box in that frame. While the
// programs are checked (linprog_checked), every point is proved to lie in the zonotope up to
// rounding.
//
// Syntax:
//           Z = Zonotope::enclose_points(points);
//           Z = Zonotope::enclose_points(points, method);
//           Z = Zonotope::enclose_points(points, U);
//
// Inputs:
//           points - the points as rows (N, n)
//           method - how the zonotope is built (optional):
//             "maiga" (default)   the compression of the cloud of least trace [2]
//             "stursberg"         the box in the frame of the principal axes [1]
//           U - an orthogonal frame (n, n), which gives the "stursberg" zonotope for any U
//
// Outputs:
//           Z - a zonotope that contains every point
//
// Guarantee: outer
//
// See also: enclose, interval
//
// References:
//    [1] O. Stursberg, B. H. Krogh. "Efficient representation and computation of reachable sets
//        for hybrid systems", HSCC 2003, LNCS 2623, pp. 482-497.
//    [2] M. Maiga, N. Ramdani, L. Trave-Massuyes, C. Combastel. "A comprehensive method for
//        reachability analysis of uncertain nonlinear hybrid systems", IEEE TAC, 2016.

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/enclosePoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/methods.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_require_proved.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Compression -------------------------------------------------------------------------------------

/// The interval enclosure of the columns of X (n, N): its center and radius as columns (n, 1), as
/// interval.enclosePoints.
std::pair<Tensor, Tensor> aux_box_of_points(const Tensor &X) {
    const Interval box(X.min(-1), X.max(-1));
    return {box.center().expand_dims(-1), box.half_width().expand_dims(-1)};
}

/// The columns of X moved towards the origin along g by at most |g|.
Tensor aux_compress(const Tensor &X, const Tensor &g) {
    const Tensor length = g.vector_norm(Tensor::Norm::two, -2, true);
    // g vanishes where the cloud is a single point or u is orthogonal to r; nothing to compress
    if (length.detach().item() == 0.0) {
        return X;
    }
    const Tensor u = g.divide(length);
    const Tensor d = u.matrix_transpose().matmul(X).minimum(length).maximum(length.negative());
    return X - u.matmul(d);
}

/// The zonotope of n compressions of the cloud at the ratio, then its box.
Zonotope aux_cloud_to_zonotope(Tensor X, double ratio) {
    const int64_t n = X.shape()[0];
    Tensor c = X.zeros_like({n, 1});
    std::vector<Tensor> generators;
    for (int64_t iter = 0; iter < n; ++iter) {
        const auto [mid, r] = aux_box_of_points(X);
        X = X - mid;
        const Tensor u = X.svd()[0].slice(-1, 0, 1);
        const Tensor g = u.multiply(u.matrix_transpose().matmul(r).abs() * ratio);
        X = aux_compress(X, g);
        c = c + mid;
        generators.push_back(g);
    }
    const auto [mid, r] = aux_box_of_points(X);
    generators.push_back(r.diag());
    return Zonotope((c + mid).squeeze(-1), Tensor::concat(generators, -1).matrix_transpose());
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the points are refused: they must be a nonempty matrix of rows.
void aux_check_inputs(const Tensor &points) {
    if (points.ndim() == 2 && points.shape()[0] >= 1 && points.shape()[1] >= 1) {
        return;
    }
    CORA_FAIL(Error::wrong_value,
              ("the points must be a nonempty matrix (N, n) of rows, got the shape " +
               shape_text(points.shape())));
}

/// The box around the points (columns (n, N)) in the frame U, as a zonotope.
Zonotope aux_in_frame(const Tensor &points, const Tensor &U) {
    const int64_t N = points.shape()[1];
    // the box around the points in the frame U, as a zonotope
    const Tensor mean = points.sum(-1, true) / double(N);
    const Tensor sample = points - mean;
    const Tensor oriented = U.matrix_transpose().matmul(sample);
    const Tensor top = oriented.max(-1, true), bottom = oriented.min(-1, true);
    return Zonotope((mean + U.matmul((top + bottom) / 2.0)).squeeze(-1),
                    (U.multiply(((top - bottom) * 0.5).matrix_transpose())).matrix_transpose());
}

/// The principal axes of the covariance of the cloud of columns (n, N): the left singular vectors.
Tensor aux_principal_axes(const Tensor &columns) {
    const int64_t N = columns.shape()[1];
    const Tensor sample = columns - columns.mean(-1, true);
    const Tensor covariance =
        sample.matmul(sample.matrix_transpose()) / double(std::max<int64_t>(N - 1, 1));
    return covariance.svd()[0];
}

/// Of the compressions of the cloud of columns at 100 ratios, the one with the least trace of G'G.
Zonotope aux_least_trace(const Tensor &columns) {
    std::optional<Zonotope> best;
    double least = std::numeric_limits<double>::infinity();
    for (int i = 1; i <= 100; ++i) {
        const Zonotope Z = aux_cloud_to_zonotope(columns, i / 100.0);
        const Tensor &G = Z.generators().matrix_transpose();
        const double trace = G.matrix_transpose().matmul(G).trace().detach().item();
        if (trace < least) {
            least = trace;
            best = Z;
        }
    }
    return *best;
}

/// While the programs are checked, Z only if it is proved to hold every point (N, n) up to
/// rounding.
Zonotope aux_checked(Zonotope Z, const Tensor &points) {
    priv_require_proved(
        [&] { return priv_points_proved(priv_host_con_zonotope(ConZonotope(Z)), points); });
    return Z;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::enclose_points are wrong.
void aux_check_inputs(const Tensor &points, const Tensor &U) {
    aux_check_inputs(points);
    const int64_t n = points.shape()[1];
    // the frame must be square
    if (!(U.ndim() == 2 && U.shape()[0] == n && U.shape()[1] == n)) {
        CORA_FAIL(Error::dimension_mismatch, "the frame must be a matrix (" + std::to_string(n) +
                                                 ", " + std::to_string(n) + "), got the shape " +
                                                 shape_text(U.shape()));
    }
}

/// Raises if the inputs of Zonotope::enclose_points are wrong.
void aux_check_inputs(const Tensor &points, const std::string &method) {
    aux_check_inputs(points);
    // the two methods
    if (!methods::zonotope_enclose_points().has(method)) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'maiga' or 'stursberg', got '" + method + "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope priv_enclose_points_by(const Tensor &points, bool principal) {
    // check inputs
    InputChecks checks;

    // 1. the algorithms run on columns (n, N)
    const Tensor columns = points.matrix_transpose();
    // 2. stursberg: the box in the frame of the principal axes of the cloud
    if (principal) {
        return aux_checked(aux_in_frame(columns, aux_principal_axes(columns)), points);
    }
    // 3. maiga: the compression of the cloud of least trace
    return aux_checked(aux_least_trace(columns), points);
}


Zonotope Zonotope::enclose_points(const Tensor &points, const Tensor &U) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(points, U);
    }

    // 1. the box around the points in the frame U
    return aux_checked(aux_in_frame(points.matrix_transpose(), U), points);
}

Zonotope Zonotope::enclose_points(const Tensor &points, const std::string &method) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(points, method);
    }

    // 1. by the method of that name, of the library or an own one
    return methods::zonotope_enclose_points().call(method, points);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
