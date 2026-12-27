// display - the display of a Taylor model
//
// The polynomial, its terms by degree, then the remainder interval; the variables are a1, a2, ...
//
// Syntax:
//           std::cout << display(T);
//
// Inputs:
//           T - a Taylor model
//
// Outputs:
//           record - the record of display, repr and to_json
//
// See also: display.h

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// One term without its sign: |c| a1^2 a3.
std::string aux_term(const Taylm::Monomial &m, double c) {
    std::ostringstream s;
    s.precision(5);
    s << (c < 0 ? -c : c);
    for (std::size_t k = 0; k < m.size(); ++k) {
        if (m[k] > 0) {
            s << "*a" << k + 1;
            if (m[k] > 1) {
                s << '^' << m[k];
            }
        }
    }
    return s.str();
}

/// The polynomial, its terms by degree.
std::string aux_polynomial(const Taylm &T) {
    std::vector<std::pair<Taylm::Monomial, double>> terms(T.get_coef().begin(), T.get_coef().end());
    std::sort(terms.begin(), terms.end(), [](const auto &a, const auto &b) {
        const int left = std::accumulate(a.first.begin(), a.first.end(), 0);
        const int right = std::accumulate(b.first.begin(), b.first.end(), 0);
        // by degree, then a1 before a2
        return left < right || (left == right && b.first < a.first);
    });
    std::string s;
    for (const auto &[m, c] : terms) {
        s += s.empty() ? (c < 0 ? "-" : "") : (c < 0 ? " - " : " + ");
        s += aux_term(m, c);
    }
    return s.empty() ? "0" : s;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Record Taylm::record() const {
    // check inputs
    InputChecks checks;

    // 1. the polynomial and the remainder
    std::ostringstream remainder;
    remainder.precision(5);
    remainder << '[' << rem_lo_ << ", " << rem_hi_ << ']';
    // 2. both as one line
    const std::string line = aux_polynomial(*this) + " + " + remainder.str();
    return Record{.type = "Taylm",
                  .summary = line,
                  .fields = {{"num_vars", std::int64_t(vars_)},
                             {"max_order", std::int64_t(max_order_)},
                             {"model", line}},
                  .variable = "T",
                  .printable = false};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
