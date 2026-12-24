// representsa - whether Taylor models are proven to be a special set
//
// 'emptySet': the remainder of some model holds no number. 'point': every coefficient of a term
// that has a variable is within tol of 0, and every remainder is within tol of [0, 0]. True proves
// it, false says nothing. CORA converts to a polynomial zonotope and asks that set, for every type.
//
// Syntax:
//           bool res = Taylm::representsa(T, type);
//           bool res = Taylm::representsa(T, type, tol);
//
// Inputs:
//           T - the models of the coordinates, at least one
//           type - which set:
//             "emptySet"   no point
//             "point"      a single point
//           tol - how far from 0 a coefficient or bound may be (optional, default: 0)
//
// Outputs:
//           res - true if proven; another type is Error::not_supported
//
// See also: empty

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@taylm/representsa.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/taylm/taylm.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the remainder of the model holds no number.
bool aux_no_value(const Taylm &T) { return T.remainder()[1] < T.remainder()[0]; }

/// Whether the model is the single value of its constant term, up to tol.
bool aux_is_point(const Taylm &T, double tol) {
    const auto &terms = T.get_coef();
    const bool flat = std::all_of(terms.begin(), terms.end(), [&](const auto &term) {
        const bool constant =
            std::all_of(term.first.begin(), term.first.end(), [](int e) { return e == 0; });
        return constant || std::abs(term.second) <= tol;
    });
    return flat && std::abs(T.remainder()[0]) <= tol && std::abs(T.remainder()[1]) <= tol;
}

/// Raises if the inputs of Taylm::representsa are wrong.
void aux_check_inputs(const std::vector<Taylm> &T, const std::string &type) {
    if (T.empty()) {
        CORA_FAIL(Error::wrong_value, "it needs at least one model");
    }
    if (type != "emptySet" && type != "point") {
        CORA_FAIL(Error::not_supported, "the type is 'emptySet' or 'point', not '" + type + "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Taylm::representsa(const std::vector<Taylm> &T, const std::string &type, Tol tol) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(T, type);
    }

    // 1. no tolerance unless given
    const double slack = tol.value_or(0.0);
    // 2. one empty coordinate empties the set
    if (type == "emptySet") {
        return std::any_of(T.begin(), T.end(), aux_no_value);
    }
    // 3. every coordinate a single value
    return std::all_of(T.begin(), T.end(),
                       [&](const Taylm &model) { return aux_is_point(model, slack); });
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
