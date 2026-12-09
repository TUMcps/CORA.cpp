// isequal - whether two polynomial zonotopes have the same data
//
// Both sets are compacted. They are equal if they have the same dimension, the same identifiers and
// the same numbers of dependent and independent generators, if the centers agree, if the dependent
// generators with their exponents (over the common identifiers) agree up to order, and if the
// independent generators agree up to order and sign, every entry within tol. Equal data denote one
// set; the converse need not hold. A zonotope or an interval is compared as a polynomial zonotope
// on the identifiers of this set (if it has as many factors, in their order; the conversion gives
// new ones); an empty interval is not equal to anything.
//
// Syntax:
//           res = pZ.isequal(S);
//           res = pZ.isequal(S, tol);
//           res = pZ.isequal(Z, tol);
//           res = pZ.isequal(I, tol);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           S - a polynomial zonotope
//           Z - a zonotope, not a batch
//           I - an interval
//           tol - how far two entries may differ; optional, default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           res - true if the data agree; false for a different dimension
//
// See also: compact, exact_plus

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the rows of A and of B (m rows of n entries) agree up to order, each row of A taking
/// the first unused row of B within tol (with the opposite sign too if `signed_` is false). The
/// exponents are the last entries of a row.
bool aux_same_rows(const std::vector<std::vector<double>> &A,
                   const std::vector<std::vector<double>> &B, bool signed_, double tol) {
    std::vector<bool> used(B.size(), false);
    const auto agree = [&](const std::vector<double> &a, const std::vector<double> &b, double s) {
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (!within_tol(a[i], s * b[i], tol)) {
                return false;
            }
        }
        return true;
    };
    for (const std::vector<double> &a : A) {
        bool found = false;
        for (std::size_t j = 0; j < B.size() && !found; ++j) {
            if (!used[j] && (agree(a, B[j], 1.0) || (!signed_ && agree(a, B[j], -1.0)))) {
                found = used[j] = true;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}


// The generators ---------------------------------------------------------------------------------

/// The rows of G with the exponents (reordered to the identifiers `position` of `rows`) appended.
std::vector<std::vector<double>>
aux_dependent(const PolyZonotope &P, const std::vector<std::size_t> &position, std::size_t rows) {
    // the exponents over the common identifiers, appended to each generator
    const Exponents E = priv_extend_exponents(P.exponents(), position, rows);
    const int64_t n = P.dim();
    const std::vector<double> g = P.generators().data();
    std::vector<std::vector<double>> out;
    // each row: the generator, then its exponents
    for (std::size_t j = 0; j < E.size(); ++j) {
        std::vector<double> row(g.begin() + std::ptrdiff_t(std::size_t(n) * j),
                                g.begin() + std::ptrdiff_t(std::size_t(n) * (j + 1)));
        row.insert(row.end(), E[j].begin(), E[j].end());
        out.push_back(std::move(row));
    }
    return out;
}

std::vector<std::vector<double>> aux_independent(const PolyZonotope &P) {
    // one row of n entries per independent generator
    const int64_t n = P.dim();
    const std::vector<double> g = P.independent_generators().data();
    std::vector<std::vector<double>> out;
    out.reserve(std::size_t(P.independent_generators().shape()[0]));
    for (int64_t j = 0; j < P.independent_generators().shape()[0]; ++j) {
        out.emplace_back(g.begin() + std::ptrdiff_t(j * n),
                         g.begin() + std::ptrdiff_t((j + 1) * n));
    }
    return out;
}


// The comparison ---------------------------------------------------------------------------------

/// Whether the polynomial zonotopes are equal up to tol.
bool aux_isequal(const PolyZonotope &P, const PolyZonotope &S, double tol) {
    if (S.dim() != P.dim()) {
        return false;
    }
    const PolyZonotope a = P.compact(), b = S.compact();
    if (a.num_dependent() != b.num_dependent() ||
        a.independent_generators().shape()[0] != b.independent_generators().shape()[0]) {
        return false;
    }
    std::vector<int64_t> ia = a.ids(), ib = b.ids();
    std::sort(ia.begin(), ia.end());
    std::sort(ib.begin(), ib.end());
    if (ia != ib) {
        return false;
    }
    // the same identifiers, in the order of their union
    const MergedIds ids = priv_merge_ids(a.ids(), b.ids());
    if (!aux_same_rows(aux_dependent(a, ids.position1, ids.id.size()),
                       aux_dependent(b, ids.position2, ids.id.size()), true, tol) ||
        !aux_same_rows(aux_independent(a), aux_independent(b), false, tol)) {
        return false;
    }
    // the centers
    const std::vector<double> ca = a.center().data(), cb = b.center().data();
    for (std::size_t i = 0; i < ca.size(); ++i) {
        if (!within_tol(ca[i], cb[i], tol)) {
            return false;
        }
    }
    return true;
}


/// The conversion S of a zonotope or a box, on the identifiers of P if both have as many: the
/// conversion has new identifiers, and a set with others than the zonotope's is a different data.
PolyZonotope aux_on_ids_of(const PolyZonotope &P, const PolyZonotope &S) {
    return S.ids().size() == P.ids().size() ? S.replace_id(P.ids()) : S;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::isequal are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &c) {
    check_tol(tol_arg, c.dtype(), "isequal");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool PolyZonotope::isequal(const PolyZonotope &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, c_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());

    // 2. compare
    return aux_isequal(*this, S, tol);
}

bool PolyZonotope::isequal(const Zonotope &Z, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, c_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());

    // 2. compare as polynomial zonotope
    return aux_isequal(*this, aux_on_ids_of(*this, PolyZonotope(Z)), tol);
}

bool PolyZonotope::isequal(const Interval &I, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, c_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());

    // 2. compare as polynomial zonotope
    return !I.is_empty() && aux_isequal(*this, aux_on_ids_of(*this, PolyZonotope(I)), tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
