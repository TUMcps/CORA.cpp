// get_subset - a polynomial zonotope with factors fixed to values or restricted to intervals
//
// A factor given a value v is substituted: each generator that uses it is scaled by the power v^e
// of its exponent e. Of several values only the first may lie outside [-1, 1] (Error::wrong_value
// otherwise): a later substitution of a larger value is not proven. A factor given an interval [c -
// r, c + r] of [-1, 1] is replaced by c + r a, a in [-1, 1]: each generator of exponent e in it
// becomes e + 1 generators with the terms of (c + r a)^e, and an interval that is [-1, 1] changes
// nothing. The factors are treated one after the other. Afterwards equal exponents add up, the
// generators without exponents move to the center and the factors that no generator uses go. A set
// that is left without generators is a point, returned as a polynomial zonotope.
//
// Syntax:
//           S = pZ.get_subset(ids, val);
//           S = pZ.get_subset(ids, I);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           ids - the identifiers of the factors that change; Error::wrong_value if the set lacks
//             one
//           val - the value of each factor (k), one per identifier, k at least the number of ids;
//             all but the first in [-1, 1]
//           I - the interval of each factor, one per identifier, not empty; the factor i is
//             replaced by center(I)_i + radius(I)_i a
//
// Outputs:
//           S - the subset, without the factors ids when they were fixed
//
// See also: resolve, rm_id

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       23-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/getSubset.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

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

/// The generators and exponents while the factors are substituted one after the other.
struct State {
    Tensor G;
    Exponents E;
};

/// The position of the identifier, refused if the set lacks it.
std::size_t aux_position(const std::vector<int64_t> &ids, int64_t id) {
    const int64_t at = priv_find_id(ids, id);
    if (at < 0) {
        CORA_FAIL(Error::wrong_value, "ids must contain the identifiers of the "
                                      "factors that are changed");
    }
    return std::size_t(at);
}


// The point ---------------------------------------------------------------------------------------

/// The factor at `at` set to the value v (1 entry): every generator that uses it is scaled by v^e,
/// the power multiplied up one factor at a time from 1 (not by pow).
void aux_point(State &s, std::size_t at, const Tensor &v) {
    int e_max = 0;
    for (const std::vector<int> &col : s.E) {
        e_max = std::max(e_max, col[at]);
    }
    if (e_max == 0) {
        return;
    }
    std::vector<Tensor> powers = {v.ones_like()};
    for (int e = 1; e <= e_max; ++e) {
        powers.push_back(powers.back().multiply(v));
    }
    std::vector<Tensor> scale;
    for (std::vector<int> &col : s.E) {
        scale.push_back(powers[std::size_t(col[at])]);
        col[at] = 0;
    }
    s.G = s.G.multiply(Tensor::concat(scale, 0).expand_dims(-1));
}


// The interval ------------------------------------------------------------------------------------

/// The coefficients of (b a + c)^e by the powers of a, highest first: the e-fold convolution of
/// [b c].
std::vector<std::vector<Tensor>> aux_coefficients(const Tensor &c, const Tensor &b, int e_max) {
    std::vector<std::vector<Tensor>> coeffs = {{}, {b, c}};
    for (int e = 2; e <= e_max; ++e) {
        const std::vector<Tensor> &u = coeffs.back();
        std::vector<Tensor> y;
        for (std::size_t k = 0; k <= u.size(); ++k) {
            if (k == 0) {
                y.push_back(u[0].multiply(b));
            } else if (k == u.size()) {
                y.push_back(u[k - 1].multiply(c));
            } else {
                y.push_back(u[k - 1].multiply(c) + u[k].multiply(b));
            }
        }
        coeffs.push_back(std::move(y));
    }
    return coeffs;
}

/// The factor at `at` replaced by c + r a: the binomial expansion of every generator that uses it.
void aux_box(State &s, std::size_t at, const Tensor &c, const Tensor &r) {
    int e_max = 0;
    for (const std::vector<int> &col : s.E) {
        e_max = std::max(e_max, col[at]);
    }
    if (e_max == 0) {
        return;
    }
    const std::vector<std::vector<Tensor>> coeffs = aux_coefficients(c, r, e_max);
    // a generator that uses the factor: the constant term stays, one column per other term
    std::vector<Tensor> scale;
    std::vector<int64_t> source;
    std::vector<Tensor> coefficient;
    Exponents appended;
    for (std::size_t j = 0; j < s.E.size(); ++j) {
        const int e = s.E[j][at];
        scale.push_back(e == 0 ? c.ones_like() : coeffs[std::size_t(e)].back());
        for (int t = 0; t < e; ++t) {
            source.push_back(int64_t(j));
            coefficient.push_back(coeffs[std::size_t(e)][std::size_t(t)]);
            appended.push_back(s.E[j]);
            appended.back()[at] = e - t;
        }
        s.E[j][at] = 0;
    }
    // the old columns scaled by the constant term, the new ones appended
    Tensor G = s.G.multiply(Tensor::concat(scale, 0).expand_dims(-1));
    if (!source.empty()) {
        const Tensor more =
            priv_rows(s.G, source).multiply(Tensor::concat(coefficient, 0).expand_dims(-1));
        G = Tensor::concat({G, more}, -2);
        s.E.insert(s.E.end(), appended.begin(), appended.end());
    }
    s.G = std::move(G);
}

/// The set of the new generators: equal exponents merged, constants in the center.
PolyZonotope aux_finish(const PolyZonotope &set, State &s) {
    return with_shape_of(
        priv_merged_set(set.center(), s.G, set.independent_generators(), s.E, set.ids()), set);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::get_subset are wrong.
void aux_check_inputs(const Tensor &val, const std::vector<int64_t> &ids) {
    if (!(val.ndim() == 1 && val.shape()[0] >= int64_t(ids.size()))) {
        CORA_FAIL(Error::wrong_value, std::string("val needs one value per identifier"));
    }
    // the substitutions after the first are proven for values in [-1, 1] only
    for (std::size_t i = 1; i < ids.size(); ++i) {
        if (!(std::abs(val.slice(-1, int64_t(i), int64_t(i) + 1).item()) <= 1.0)) {
            CORA_FAIL(Error::wrong_value, std::string("several factors take values in [-1, 1] "
                                                      "only; the first may lie outside"));
        }
    }
}

/// Raises if the inputs of PolyZonotope::get_subset are wrong.
void aux_check_inputs(const Interval &val, const std::vector<int64_t> &ids) {
    if (!(!val.is_empty())) {
        CORA_FAIL(Error::wrong_value, std::string("val should not be empty"));
    }
    if (!(val.inf().ndim() == 1 && val.inf().shape()[0] >= int64_t(ids.size()))) {
        CORA_FAIL(Error::wrong_value, std::string("val needs one interval per identifier"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::get_subset(const std::vector<int64_t> &ids, const Tensor &val) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(val, ids);
    }

    // 1. the generators and exponents
    State s{G_, E_};
    // 2. one factor after the other
    for (std::size_t i = 0; i < ids.size(); ++i) {
        aux_point(s, aux_position(id_, ids[i]), val.slice(-1, int64_t(i), int64_t(i) + 1));
    }
    // 3. the set without the factors
    return aux_finish(*this, s);
}

PolyZonotope PolyZonotope::get_subset(const std::vector<int64_t> &ids, const Interval &val) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(val, ids);
    }

    // 1. the center and the radius of every interval
    const Tensor center = val.center(), radius = (val.sup() - val.inf()) * 0.5;
    // 2. the generators and exponents
    State s{G_, E_};
    // 3. one factor after the other
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const Tensor c = center.slice(-1, int64_t(i), int64_t(i) + 1),
                     r = radius.slice(-1, int64_t(i), int64_t(i) + 1);
        // the factor ranging over [-1, 1] itself stays
        if (r.item() == 1.0 && c.item() == 0.0) {
            continue;
        }
        aux_box(s, aux_position(id_, ids[i]), c, r);
    }
    // 4. the set without the factors
    return aux_finish(*this, s);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
