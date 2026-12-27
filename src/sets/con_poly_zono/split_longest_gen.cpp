// split_longest_gen - the two halves of a constrained polynomial zonotope along its longest factor
//
// Each factor is measured by the sum of the squared lengths of the generators that use it, an
// all-even generator at half its length. A generator that is a factor alone to the power 1, the
// only one to use that factor, does not count unless every generator is such. The first factor of
// the largest measure is split (split_dep_factor). A set without factors is returned twice.
//
// Syntax:
//           [S1, S2] = cPZ.split_longest_gen();
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//
// Outputs:
//           S1 - the half where the factor lies in [-1, 0]
//           S2 - the half where the factor lies in [0, 1]
//
// See also: split_dep_factor, split

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/splitLongestGen.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/global/settings.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether column j is factor i alone, to the power 1, and factor i appears nowhere else.
bool aux_alone(const Exponents &E, std::size_t i, std::size_t j) {
    int total = 0;
    for (const std::vector<int> &col : E) {
        total += col[i];
    }
    if (total != 1 || E[j][i] != 1) {
        return false;
    }
    for (std::size_t k = 0; k < E[j].size(); ++k) {
        if (k != i && E[j][k] != 0) {
            return false;
        }
    }
    return true;
}

/// The columns that are lone linear ones (a factor alone, to the power 1).
std::vector<bool> aux_alone_columns(const Exponents &E, std::size_t p) {
    std::vector<bool> alone(E.size(), false);
    for (std::size_t j = 0; j < E.size(); ++j) {
        for (std::size_t i = 0; i < p && !alone[j]; ++i) {
            if (aux_alone(E, i, j)) {
                alone[j] = true;
            }
        }
    }
    return alone;
}

/// The squared length of each generator column of the host matrix g (h, n), an all-even one
/// halved first.
std::vector<double> aux_squared_lengths(const Exponents &E, const std::vector<double> &g,
                                        std::size_t n) {
    std::vector<double> len(E.size());
    for (std::size_t j = 0; j < E.size(); ++j) {
        bool even = true;
        for (const int e : E[j]) {
            even = even && e % 2 == 0;
        }
        double s = 0;
        for (std::size_t r = n; r-- > 0;) {
            const double v = even ? g[j * n + r] * 0.5 : g[j * n + r];
            s = v * v + s;
        }
        len[j] = s;
    }
    return len;
}

/// The factor with the largest measure: the sum of the lengths of the columns that count (all but
/// the lone linear ones, unless all count) that read it; the first of the largest.
std::size_t aux_longest_factor(const Exponents &E, const std::vector<bool> &alone, bool all,
                               const std::vector<double> &len, std::size_t p) {
    std::size_t best = 0;
    double best_len = 0;
    for (std::size_t i = 0; i < p; ++i) {
        double s = 0;
        for (std::size_t j = E.size(); j-- > 0;) {
            s = ((all || !alone[j]) && E[j][i] > 0 ? len[j] : 0.0) + s;
        }
        if (i == 0 || !(s <= best_len)) {
            best = i;
            best_len = s;
        }
    }
    return best;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<int64_t> ConPolyZono::longest_gen_factor() const {
    // check inputs
    InputChecks checks;

    // 1. the exponents
    const Exponents &E = exponents();
    // 2. no factor
    if (ids().empty()) {
        return std::nullopt;
    }
    // 3. the lone linear columns, which count only if every column is one
    const std::vector<bool> alone = aux_alone_columns(E, ids().size());
    // 4. whether every column counts
    const bool all = std::count(alone.begin(), alone.end(), true) >= std::ptrdiff_t(E.size());
    // 5. the squared length of each column
    const std::vector<double> len = aux_squared_lengths(E, generators().data(), std::size_t(dim()));
    // 6. the factor with the largest measure
    const std::size_t best = aux_longest_factor(E, alone, all, len, ids().size());
    // 7. its identifier
    return ids()[best];
}

std::pair<ConPolyZono, ConPolyZono> ConPolyZono::split_longest_gen() const {
    // check inputs
    InputChecks checks;

    // 1. the factor of the longest generators
    const std::optional<int64_t> factor = longest_gen_factor();
    // 2. split along it; without one there is nothing to split
    return factor ? split_dep_factor(*factor) : std::pair<ConPolyZono, ConPolyZono>{*this, *this};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
