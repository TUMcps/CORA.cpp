// con_zonotope - the constrained zonotope of a polytope
//
// Method "exact:supportFunc" takes the interval enclosure of the set (the argument box, else the
// interval hull) as the zonotope and the rows as constraints with slack factors. Method
// "exact:vertices" does so around the interval enclosure of the vertices, the slack from their
// extremes (Theorem 1 of Scott et al.). The empty set gives ConZonotope::empty(n); R^n and any
// unbounded set are Error::special_error. Not a batch.
//
// Syntax:
//           cz = P.con_zonotope();
//           cz = P.con_zonotope(method);
//           cz = P.con_zonotope(method, box);
//
// Inputs:
//           P - bounded polytope of dimension n
//           method - how the constrained zonotope is built (optional):
//             "exact:supportFunc" (default)   the interval enclosure of the set, the rows as
//                                             constraints
//             "exact:vertices"                the interval enclosure of the vertices, the slack
//                                             from them
//           box - an interval of dimension n that contains P, used by "exact:supportFunc";
//             optional, default: the interval hull of P
//
// Outputs:
//           cz - the same set as a constrained zonotope
//
// See also: Polytope::interval, ConZonotope::ConZonotope
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@polytope/conZonotope.m
// CORA: contSet/@polytope/private/priv_conZonotope_supportFunc.m
// CORA: contSet/@polytope/private/priv_conZonotope_vertices.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The error of a set that has no constrained zonotope.
[[noreturn]] void aux_unbounded() {
    CORA_FAIL(Error::special_error, "Polytope is unbounded and can therefore not be converted "
                                    "into a constrained zonotope.");
}

/// The constrained zonotope around the interval [lo, hi] (columns) of the rows A_all x <= or =
/// b_all whose bound of the row i over the set is sigma_i: the factors of the interval and one
/// slack factor per row, (sigma - b)/2 wide.
ConZonotope aux_around_box(const Tensor &lo, const Tensor &hi, const Tensor &A_all,
                           const Tensor &b_all, const Tensor &sigma) {
    const int64_t n = lo.shape()[0], rows = A_all.shape()[0];
    const Tensor c = (lo + hi) * 0.5, G = ((hi - lo) * 0.5).diag();
    return {c.squeeze(-1), (Tensor::concat({G, G.zeros_like({n, rows})}, -1)).matrix_transpose(),
            Tensor::concat({A_all.matmul(G), ((sigma - b_all) * 0.5).diag()}, -1),
            ((b_all + sigma) * 0.5 - A_all.matmul(c)).squeeze(-1)};
}


// Steps -------------------------------------------------------------------------------------------

/// The constrained zonotope from the vertices of a bounded polytope: the interval enclosure of the
/// vertices, the slack of each row from its least value over them.
ConZonotope aux_by_vertices(const Polytope &P) {
    const int64_t n = P.dim();
    if (!priv_polytope_is_bounded(P)) {
        aux_unbounded();
    }
    const Rows vertices = priv_polytope_vertices(P);
    // the vertices and the constraints give the bounds of the rows
    if (vertices.empty()) {
        return ConZonotope::empty(n);
    }
    const Polytope::Constraints C = P.constraints();
    // the vertices and the offsets as columns, the constrained zonotope's layout
    const Tensor V =
        priv_points_tensor(P.is_h_rep() ? P.A() : P.V(), n, vertices).matrix_transpose();
    const Tensor A_all = Tensor::concat({C.A, C.Ae}, 0),
                 b_all = Tensor::concat({C.b, C.be}, 0).expand_dims(-1);
    // the least value of each row over the vertices
    return aux_around_box(V.min(-1, true), V.max(-1, true), A_all, b_all,
                          A_all.matmul(V).min(-1, true));
}

/// The constrained zonotope from the interval enclosure of the polytope (given, else its interval):
/// the slack of each row from its least value over the interval.
ConZonotope aux_by_box(const Polytope &P, const std::optional<Interval> &box) {
    const Interval B = box ? *box : P.interval();
    if (B.is_empty()) {
        return ConZonotope::empty(P.dim());
    }
    if (B.inf().detach().isinf().max().item() > 0.0 ||
        B.sup().detach().isinf().max().item() > 0.0) {
        aux_unbounded();
    }
    const Polytope::Constraints C = P.constraints();
    const Tensor A_all = Tensor::concat({C.A, C.Ae}, 0),
                 b_all = Tensor::concat({C.b, C.be}, 0).expand_dims(-1);
    // the least value of an inequality row over the interval (lower bound if positive, else upper)
    const Tensor lo = B.inf().expand_dims(-2), hi = B.sup().expand_dims(-2); // rows (1, n)
    const Tensor corner = Tensor::where(C.A.less(C.A.zeros_like()), hi, lo);
    const Tensor sigma_inequalities =
        C.A.shape()[0] == 0 ? C.b.expand_dims(-1) : C.A.multiply(corner).sum(-1, true);
    const Tensor sigma = Tensor::concat({sigma_inequalities, C.be.expand_dims(-1)}, 0);
    return aux_around_box(B.inf().expand_dims(-1), B.sup().expand_dims(-1), A_all, b_all, sigma);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::con_zonotope are wrong.
void aux_check_inputs(const std::string &method, const std::optional<Interval> &box, int64_t n) {
    if (!(method == "exact:vertices" || method == "exact:supportFunc")) {
        CORA_FAIL(Error::wrong_value, "con_zonotope: the method must be 'exact:vertices' or "
                                      "'exact:supportFunc', got '" +
                                          method + "'");
    }
    if (!(!box || box->dim() == n)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "con_zonotope: the interval must have the dimension of the polytope, " +
                      std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope Polytope::con_zonotope(const std::string &method,
                                   const std::optional<Interval> &box) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, box, dim());
    }

    // 1. a set without bounds has no constrained zonotope
    if (priv_is_fullspace(*this)) {
        aux_unbounded();
    }
    // 2. no vertices: the empty set
    if (priv_has_no_vertices(*this)) {
        return ConZonotope::empty(dim());
    }
    // 3. from the vertices
    if (method == "exact:vertices") {
        return aux_by_vertices(*this);
    }
    // 4. else from the interval enclosure of the set
    return aux_by_box(*this, box);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
