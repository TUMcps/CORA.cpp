// split_dep_factor - the two halves of a polynomial zonotope along one dependent factor
//
// The factor a in [-1, 1] is replaced by (a + 1)/2 for the first half and by (a - 1)/2 for the
// second, both again ranging over [-1, 1]. A generator with the exponent i of the factor becomes i
// + 1 generators with the exponents 0, ..., i of it and the coefficients 0.5^i binom(i, m) (times
// (-1)^(i-m) for the second half). The generators that lose all their exponents move to the center.
// The halves cover the set and have the identifiers of the set. The factor is split along its
// highest exponent, which adds no factor (docs/cora-differences.md).
//
// Syntax:
//           [S1, S2] = pZ.split_dep_factor(id);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           id - the identifier of the factor to split (Error::wrong_value if the set lacks it)
//
// Outputs:
//           S1 - the half where the factor lies in [0, 1]
//           S2 - the half where the factor lies in [-1, 0]
//
// See also: split_longest_gen

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/splitDepFactor.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The columns -------------------------------------------------------------------------------------

/// The generators of one half, as columns of n entries, with their exponents.
struct Columns {
    std::vector<std::vector<double>> g;
    Exponents E;
};

/// The row i of Pascal's triangle: binom(i, 0), ..., binom(i, i).
std::vector<double> aux_pascal(int i) {
    std::vector<double> row = {1.0};
    for (int k = 0; k < i; ++k) {
        std::vector<double> next(row.size() + 1, 1.0);
        for (std::size_t m = 1; m < row.size(); ++m) {
            next[m] = row[m - 1] + row[m];
        }
        row = std::move(next);
    }
    return row;
}

/// The set from the columns: those without any exponent join the center, in order.
CORA_FROM_NUMBERS PolyZonotope aux_assemble(const PolyZonotope &base, const Columns &cols) {
    const int64_t n = base.center().shape()[0];
    std::vector<double> c = base.center().data();
    std::vector<std::vector<double>> g;
    Exponents E;
    for (std::size_t k = 0; k < cols.g.size(); ++k) {
        const std::vector<int> &e = cols.E[k];
        if (std::all_of(e.begin(), e.end(), [](int x) { return x == 0; })) {
            for (int64_t r = 0; r < n; ++r) {
                c[std::size_t(r)] += cols.g[k][std::size_t(r)];
            }
        } else {
            g.push_back(cols.g[k]);
            E.push_back(e);
        }
    }
    // the generators as rows (h, n)
    const auto h = int64_t(g.size());
    std::vector<double> G;
    G.reserve(std::size_t(n * h));
    for (const std::vector<double> &row : g) {
        G.insert(G.end(), row.begin(), row.end());
    }
    return {Tensor::from_data(c, {n}), Tensor::from_data(G, {h, n}), base.independent_generators(),
            std::move(E), base.ids()};
}


// Steps -------------------------------------------------------------------------------------------

/// The generators (rows (h, n) in G) as columns of n numbers.
std::vector<std::vector<double>> aux_columns(const std::vector<double> &G, int64_t n, int64_t h) {
    std::vector<std::vector<double>> columns;
    for (int64_t j = 0; j < h; ++j) {
        std::vector<double> col(static_cast<std::size_t>(n));
        for (int64_t r = 0; r < n; ++r) {
            col[std::size_t(r)] = G[std::size_t(j * n + r)];
        }
        columns.push_back(std::move(col));
    }
    return columns;
}

/// The generators whose exponent of the factor `row` is 0.
Columns aux_without_factor(const std::vector<std::vector<double>> &columns, const Exponents &E,
                           std::size_t row) {
    Columns kept;
    for (std::size_t j = 0; j < columns.size(); ++j) {
        if (E[j][row] == 0) {
            kept.g.push_back(columns[j]);
            kept.E.push_back(E[j]);
        }
    }
    return kept;
}

/// Appends to both halves the generators with the factor `row`: exponent i of the factor becomes
/// the i + 1 powers of (alpha +- 1) / 2, block by block.
void aux_expand_powers(const std::vector<std::vector<double>> &columns, const Exponents &E,
                       std::size_t row, Columns &first, Columns &second) {
    int order = 0;
    for (const std::vector<int> &e : E) {
        order = std::max(order, e[row]);
    }
    for (int i = 1; i <= order; ++i) {
        const std::vector<double> binom = aux_pascal(i);
        for (int m = 0; m <= i; ++m) {
            const double c1 = std::pow(0.5, i) * binom[std::size_t(m)];
            const double c2 = c1 * ((i - m) % 2 == 0 ? 1.0 : -1.0);
            for (std::size_t j = 0; j < columns.size(); ++j) {
                if (E[j][row] != i) {
                    continue;
                }
                // the generator scaled for each half, with the exponent m of the factor
                std::vector<double> g1 = columns[j], g2 = columns[j];
                for (std::size_t r = 0; r < g1.size(); ++r) {
                    g1[r] *= c1;
                    g2[r] *= c2;
                }
                std::vector<int> e = E[j];
                e[row] = m;
                first.g.push_back(std::move(g1));
                second.g.push_back(std::move(g2));
                first.E.push_back(e);
                second.E.push_back(e);
            }
        }
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the identifier is not a factor of the set.
void aux_check_inputs(const std::vector<int64_t> &ids, int64_t id) {
    if (!(std::find(ids.begin(), ids.end(), id) != ids.end())) {
        CORA_FAIL(Error::wrong_value,
                  "split_dep_factor: the identifier " + std::to_string(id) + " is not a factor");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The halves --------------------------------------------------------------------------------------

std::pair<PolyZonotope, PolyZonotope> PolyZonotope::split_dep_factor(int64_t id) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(id_, id);
    }

    // 1. the position of the factor
    const auto row = std::size_t(std::find(id_.begin(), id_.end(), id) - id_.begin());
    // 2. the generators as columns of n numbers
    const std::vector<std::vector<double>> columns = aux_columns(G_.data(), dim(), num_dependent());
    // 3. the generators without the factor stay in both halves
    Columns first = aux_without_factor(columns, E_, row);
    // 4. the second half starts like the first
    Columns second = first;
    // 5. the generators with the factor: the powers of (alpha +- 1) / 2
    aux_expand_powers(columns, E_, row, first, second);
    // 6. the generators without any exponent left have moved to the centers
    return {aux_assemble(*this, first), aux_assemble(*this, second)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
