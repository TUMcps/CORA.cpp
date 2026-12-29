// compact - fewer rows or vertices for the same polytope
//
// The halfspace methods return the empty set or R^n if the rows say so. A polytope that also holds
// vertices keeps them. "V" keeps the extreme vertices in their order (in one dimension the least
// and the greatest, as two columns). "Ae" and the equalities of "aligned" compare up to machine
// precision, tol is not used there. Not a batch. While the programs are checked (linprog_checked),
// rows that are not proved to give the same set stay as they are.
//
// Syntax:
//           Pres = P.compact();
//           Pres = P.compact(method);
//           Pres = P.compact(method, tol);
//
// Inputs:
//           P - polytope of dimension n
//           method - what is removed (optional):
//             "all" (default)   a minimal halfspace form, every row normalized to unit length
//             "A"               the inequalities only (pairs become equalities first)
//             "Ae"              the equalities (aligned ones merged)
//             "aligned"         the aligned rows
//             "zeros"           the rows 0 <= b and 0 = b
//             "AtoAe"           exactly opposite rows a x <= c, -a x <= -c become the equality
//             "V"               the vertices that are not extreme (needs the vertex form)
//           tol - what counts as zero and as aligned; optional, default: the repository tolerance
//
// Outputs:
//           Pres - the same set with fewer rows or vertices
//
// See also: Polytope::constraints, Zonotope::compact

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/compact_.m
// CORA: contSet/@polytope/private/priv_compact_V.m
// CORA: contSet/@polytope/private/priv_copyProperties.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "sets/cont_set/private/priv_require_proved.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const char *const kMethods[] = {"all", "A", "Ae", "aligned", "zeros", "AtoAe", "V"};

/// Applies the halfspace method to H (normalized); true if H is found to be empty.
bool aux_apply(const std::string &method, HostH &H, double tol) {
    if (method == "zeros") {
        return priv_compact_zeros(H, tol);
    }
    // a zero row counts as aligned with every row, so the aligned methods remove it first
    if (method == "aligned") {
        if (priv_compact_zeros(H, tol)) {
            return true;
        }
        priv_compact_aligned_inequalities(H, tol);
        return priv_compact_aligned_equalities(H);
    }
    if (method == "AtoAe") {
        priv_compact_to_equality(H);
        return false;
    }
    if (method == "A") {
        priv_compact_to_equality(H);
        priv_compact_aligned_inequalities(H, tol);
        // the inequalities alone, CORA hands the equalities to nothing here
        HostH inequalities = H;
        inequalities.Ae.clear();
        inequalities.be.clear();
        // a row 0 <= b is no constraint; the minimal rows of the others
        const bool empty =
            priv_compact_zeros(inequalities, tol) || priv_compact_nd(inequalities, tol);
        H.A = inequalities.A;
        H.b = inequalities.b;
        return empty;
    }
    if (method == "Ae") {
        return priv_compact_zeros(H, tol) || priv_compact_aligned_equalities(H);
    }
    if (method == "all") {
        bool minimal = false;
        return priv_compact_all(H, tol, minimal);
    }
    CORA_FAIL(Error::wrong_value, "unknown method '" + method + "'");
}


// Steps -------------------------------------------------------------------------------------------

/// The compacted polytope and whether it keeps the vertices of the input (CORA copies what the
/// input knows, the vertices among it).
struct Compacted {
    Polytope set;
    bool keeps_vertices;
};

/// The extreme vertices of the vertex matrix V (p, n): the least and the greatest in 1D; V itself
/// for at most one vertex.
Tensor aux_extreme_vertices(const Tensor &V, int64_t n) {
    const Rows points = priv_host_points(V);
    if (points.size() <= 1) {
        return V;
    }
    return n == 1 ? Tensor::concat({V.min(-2, true), V.max(-2, true)}, -2)
                  : V.take(priv_extreme_points(points), -2);
}

/// The compacted set R if it is proved to be P, up to kPointsProved in the units of the rows; else
/// P as it is.
Polytope aux_checked(const Polytope &P, const Polytope &R) {
    const HostH H = priv_host_h(P.constraints()), G = priv_host_h(R.constraints());
    const bool same =
        priv_contains_rows(H, G, kPointsProved) && priv_contains_rows(G, H, kPointsProved);
    return same ? R : P;
}

/// The polytope with the halfspaces compacted by the method: a contradiction is the empty set, no
/// row left is R^n. The method "V" leaves the halfspaces to the polytope as it is.
Compacted aux_compacted(const Polytope &P, const std::string &method, double tol) {
    if (method == "V") {
        return {P, true};
    }
    HostH H = priv_host_h(P.constraints());
    priv_normalize_rows(H);
    if (aux_apply(method, H, tol)) {
        return {Polytope::empty(P.dim()), false};
    }
    if (H.A.empty() && H.Ae.empty()) {
        return {Polytope::inf(P.dim()), false};
    }
    const Polytope::Constraints C = priv_tensors_h(P.is_h_rep() ? P.A() : P.V(), H);
    const Polytope R(C.A, C.b, C.Ae, C.be);
    return {linprog_checked() ? aux_checked(P, R) : R, P.is_v_rep()};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the method is unknown, the tolerance is negative, or "V" asks for vertices the
/// polytope does not have.
void aux_check_inputs(const std::string &method, const Tol &tol, const Tensor &like, bool v_rep) {
    check_tol(tol, like.dtype());
    if (!(std::find(std::begin(kMethods), std::end(kMethods), method) != std::end(kMethods))) {
        CORA_FAIL(Error::wrong_value, "the method must be 'all', 'A', 'Ae', 'aligned', "
                                      "'zeros', 'AtoAe' or 'V', got '" +
                                          method + "'");
    }
    if (!(method != "V" || v_rep)) {
        CORA_FAIL(Error::not_supported, std::string("the vertex representation is not provided"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The compaction ----------------------------------------------------------------------------------

Polytope Polytope::compact(const std::optional<std::string> &method_arg, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method_arg.value_or("all"), tol_arg, is_h_rep() ? A_ : V_, is_v_rep());
    }

    // 1. the method
    const std::string method = method_arg.value_or("all");
    // 2. tolerance
    const double tol = resolve_tol(tol_arg, (is_h_rep() ? A_ : V_).dtype());
    // 3. the compacted polytope
    Compacted compacted = aux_compacted(*this, method, tol);
    // 4. it keeps the vertices of the input, the extreme ones for the method V
    if (compacted.keeps_vertices) {
        compacted.set.V_ = method == "V" ? aux_extreme_vertices(V_, dim()) : V_;
    }
    // 5. a matrix polytope stays one as long as it keeps its vertices
    if (compacted.set.is_v_rep()) {
        compacted.set.elem_rank_ = elem_rank_;
        compacted.set.rows_ = rows_;
    }
    // 6. the result
    return std::move(compacted.set);
}


// The interface of the set ------------------------------------------------------------------------

std::optional<std::vector<std::string>> Polytope::compact_methods_impl() const {
    // 1. the methods
    return std::vector<std::string>(std::begin(kMethods), std::end(kMethods));
}

Set Polytope::compact_impl(const std::optional<std::string> &method, Tol tol) const {
    // 1. compact
    return compact(method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
