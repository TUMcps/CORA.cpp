// priv_analytical_elimination - fixes the factors that a constraint row determines by itself
//
// A row of A x^R = b can force values of its factors in [-1, 1]: one monomial of one factor (the
// root, both signs for an even exponent), a product of two factors equal to 1 or -1 (the two pairs
// of signs), squares with coefficients of one sign and b = 0 (all zero), and linear terms at the
// end of their range (each at +-1). The values are substituted (get_subset) and the set split into
// one piece per choice, until no row forces anything. A row that no factors in [-1, 1] can meet
// drops the piece, so the union of the pieces holds the set.
//
// Syntax:
//           pieces = priv_analytical_elimination(set);
//
// Inputs:
//           set - a constrained polynomial zonotope, not a batch
//
// Outputs:
//           pieces - sets whose union holds the set, none for a set shown to be empty
//
// See also: ConPolyZono::vertices, ConPolyZono::get_subset
//
// References: none (elementary)

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/private/priv_analyticalConstraintElimination.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/con_poly_zono/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A monomial of one row: its coefficient and the factors (position, exponent) it reads.
struct Term {
    double a = 0;
    std::vector<std::pair<std::size_t, int>> factors;
};

/// A row sum of the terms = b, its constant monomials moved into b.
struct Row {
    std::vector<Term> terms;
    double b = 0;
};

/// The choices that a row leaves: each a list of (factor position, value). No choice: the row
/// cannot be met.
using Choices = std::vector<std::vector<std::pair<std::size_t, double>>>;


// Rows --------------------------------------------------------------------------------------------

/// Row i of A x^R = b.
Row aux_row(const std::vector<double> &A, const std::vector<double> &b, const Exponents &R,
            std::size_t i) {
    Row row;
    row.b = b[i];
    for (std::size_t j = 0; j < R.size(); ++j) {
        const double a = A[i * R.size() + j];
        if (a == 0) {
            continue;
        }
        Term term{a, {}};
        for (std::size_t k = 0; k < R[j].size(); ++k) {
            if (R[j][k] != 0) {
                term.factors.emplace_back(k, R[j][k]);
            }
        }
        if (term.factors.empty()) {
            row.b -= a;
        } else {
            row.terms.push_back(std::move(term));
        }
    }
    return row;
}

/// Whether the monomial takes no negative value.
bool aux_even(const Term &term) {
    return std::all_of(term.factors.begin(), term.factors.end(),
                       [](const auto &f) { return f.second % 2 == 0; });
}

/// The rounding that a row forgives.
double aux_margin(const Row &row, DType dtype) {
    double size = std::abs(row.b);
    for (const Term &term : row.terms) {
        size += std::abs(term.a);
    }
    return default_tol(dtype) * size;
}

/// Whether b lies in the range of the row over the factors in [-1, 1].
bool aux_can_hold(const Row &row, double margin) {
    double lower = 0, upper = 0;
    for (const Term &term : row.terms) {
        const double low = aux_even(term) ? 0.0 : -1.0;
        lower += std::min(term.a * low, term.a);
        upper += std::max(term.a * low, term.a);
    }
    return row.b >= lower - margin && row.b <= upper + margin;
}


// Forced values -----------------------------------------------------------------------------------

/// The choices of a row of one monomial a m = b, if they are few.
std::optional<Choices> aux_single(const Term &term, double b, double margin) {
    const double v = std::clamp(b / term.a, -1.0, 1.0);
    if (term.factors.size() == 1) {
        const auto [k, e] = term.factors[0];
        if (e % 2 != 0) {
            return Choices{{{k, std::copysign(std::pow(std::abs(v), 1.0 / e), v)}}};
        }
        const double root = std::pow(std::max(v, 0.0), 1.0 / e);
        return root == 0 ? Choices{{{k, 0.0}}} : Choices{{{k, root}}, {{k, -root}}};
    }
    const bool corner = std::abs(std::abs(b) - std::abs(term.a)) <= margin;
    if (term.factors.size() == 2 && corner && term.factors[0].second == 1 &&
        term.factors[1].second == 1) {
        const std::size_t i = term.factors[0].first, k = term.factors[1].first;
        const double s = std::copysign(1.0, v);
        return Choices{{{i, 1.0}, {k, s}}, {{i, -1.0}, {k, -s}}};
    }
    return std::nullopt;
}

/// The one choice of a row of several terms, each of one factor: squares that sum to b = 0, or
/// linear terms at the end of their range.
std::optional<Choices> aux_extreme(const Row &row) {
    std::set<std::size_t> read;
    bool squares = row.b == 0, linear = true;
    double size = 0;
    for (const Term &term : row.terms) {
        if (term.factors.size() != 1) {
            return std::nullopt;
        }
        read.insert(term.factors[0].first);
        squares = squares && aux_even(term) && (term.a > 0) == (row.terms[0].a > 0);
        linear = linear && term.factors[0].second == 1;
        size += std::abs(term.a);
    }
    const bool end = linear && read.size() == row.terms.size() && std::abs(row.b) == size;
    if (!squares && !end) {
        return std::nullopt;
    }
    std::vector<std::pair<std::size_t, double>> values;
    for (const Term &term : row.terms) {
        const double sign = std::copysign(1.0, term.a) * std::copysign(1.0, row.b);
        values.emplace_back(term.factors[0].first, squares ? 0.0 : sign);
    }
    return Choices{values};
}

/// The choices of the first row that forces values or cannot hold; none if no row does.
std::optional<Choices> aux_forced(const ConPolyZono &S) {
    const std::vector<double> A = S.A().detach().data(), b = S.b().detach().data();
    for (std::size_t i = 0; i < b.size(); ++i) {
        const Row row = aux_row(A, b, S.constraint_exponents(), i);
        const double margin = aux_margin(row, S.c().dtype());
        if (!aux_can_hold(row, margin)) {
            return Choices{};
        }
        if (row.terms.empty()) {
            continue;
        }
        std::optional<Choices> choices =
            row.terms.size() == 1 ? aux_single(row.terms[0], row.b, margin) : aux_extreme(row);
        if (choices) {
            return choices;
        }
    }
    return std::nullopt;
}

/// The set with the factors of one choice fixed, and the constant terms merged.
ConPolyZono aux_substituted(const ConPolyZono &S,
                            const std::vector<std::pair<std::size_t, double>> &values) {
    const std::vector<int64_t> &ids = S.ids();
    ConPolyZono out = S;
    for (const auto &[k, value] : values) {
        const Tensor v = Tensor::like(S.c(), {value}, {1});
        out = out.get_subset(ids[k], Interval(v, v));
    }
    return priv_compact_all(out, 0.0);
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<ConPolyZono> priv_analytical_elimination(const ConPolyZono &set) {
    // 1. the sets still to look at, and those that no row decides further
    std::vector<ConPolyZono> open = {set}, done;
    // 2. split the next set by the choices of one of its rows, until none is left
    while (!open.empty()) {
        const ConPolyZono S = std::move(open.back());
        open.pop_back();
        const std::optional<Choices> choices = aux_forced(S);
        if (!choices) {
            done.push_back(S);
            continue;
        }
        for (const auto &values : *choices) {
            open.push_back(aux_substituted(S, values));
        }
    }
    // 3. the pieces
    return done;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
