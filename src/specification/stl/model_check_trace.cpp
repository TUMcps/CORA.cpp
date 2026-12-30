// model_check_trace - whether a uniformly sampled trace satisfies a formula
//
// The formula is evaluated at every sample from the leaves up: a comparison on each state, the
// connectives sample by sample, next by the shift to the sample at the delay (within tolerance),
// finally, globally and until over the samples of the window; a release is the negation of an until
// of the negations, false for the last idx samples, whose window ends beyond the trace (idx: the
// 0-based index of the first sample at or after the window end; all samples if there is none). The
// verdict is the value at the first sample. The windows are read on the times since the first
// sample, over the samples of the trace alone: over none, globally holds and finally does not. If
// the windows of the formula end within the trace, the verdict says whether the formula holds at
// the first sample (except for rounding errors in the predicates). Error::not_supported for a trace
// that is not uniformly sampled, Error::wrong_value for times that do not increase or if x is not
// (m, n) with one time per row and enough columns, Error::reach_set_explosion for a NaN entry.
//
// Syntax:
//           res = phi.model_check_trace(x, t);
//
// Inputs:
//           phi - a formula
//           x - the states of the trace (m, n), one per row; the columns are the variables of the
//             formula in the order of get_variables, a variable x<k> bringing x1, ..., x<k> along;
//             further columns are ignored
//           t - the times of the trace (m), uniformly sampled
//
// Outputs:
//           res - whether the trace satisfies the formula at its first sample
//
// See also: stl.h, robustness

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/modelCheckTrace.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/specification/stl.h"
#include "specification/stl/private/priv_trace.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The until operator ------------------------------------------------------------------------------

using Bools = std::vector<char>;

/// The samples from which a witness of rhs within the window is reached: lhs holds from the sample
/// up to, not at, the witness (half-open, see Stl::until).
Bools aux_until(const Bools &lhs, const Bools &rhs, const std::vector<double> &t, double from,
                double to) {
    const std::size_t m = t.size();
    std::vector<std::size_t> ind;
    for (std::size_t i = 0; i < m; ++i) {
        if (t[i] >= from && t[i] <= to) {
            ind.push_back(i);
        }
    }
    Bools res(m, 0);
    // the window slides one sample per start sample cnt
    for (std::size_t cnt = 0; !ind.empty() && ind.front() < m; ++cnt) {
        ind.erase(std::remove_if(ind.begin(), ind.end(), [&](std::size_t i) { return i >= m; }),
                  ind.end());
        // the first failure of lhs from cnt on, the first witness of rhs in the window
        std::size_t a1 = 0, a2 = 0;
        bool has1 = false, has2 = false;
        for (std::size_t k = cnt; k <= ind.back() && !has1; ++k) {
            if (!lhs[k]) {
                a1 = k, has1 = true;
            }
        }
        for (std::size_t j = 0; j < ind.size() && !has2; ++j) {
            if (rhs[ind[j]]) {
                a2 = ind.front() + j, has2 = true;
            }
        }
        if (has2 && (!has1 || a2 <= a1)) {
            res[cnt] = 1;
        }
        for (std::size_t &i : ind) {
            ++i;
        }
    }
    return res;
}

/// The negation of every entry.
Bools aux_not(Bools v) {
    for (char &c : v) {
        c = !c;
    }
    return v;
}


// The recursion over the formula ------------------------------------------------------------------

/// The values of the formula at every sample.
Bools aux_recursive(const Stl &phi, const StlTrace &tr) {
    const StlKind k = phi.kind();
    const std::size_t m = tr.m;
    if (k == StlKind::true_) {
        return Bools(m, 1);
    }
    if (k == StlKind::false_) {
        return Bools(m, 0);
    }
    // a trace has states, not the sets a proposition reads
    if (k == StlKind::proposition) {
        CORA_FAIL(Error::not_supported, "an atomic proposition is checked on reachable sets "
                                        "(ReachSetAnalyzer), not on a trace");
    }
    // a comparison reads both sides at every sample
    if (k == StlKind::comparison) {
        Bools res(m, 0);
        for (std::size_t i = 0; i < m; ++i) {
            const double a = priv_eval(phi.expr_lhs(), tr.names, tr.row(i));
            const double b = priv_eval(phi.expr_rhs(), tr.names, tr.row(i));
            const StlCmp op = phi.cmp();
            res[i] = op == StlCmp::lt   ? a < b
                     : op == StlCmp::le ? a <= b
                     : op == StlCmp::gt ? a > b
                                        : a >= b;
        }
        return res;
    }
    Bools lhs = aux_recursive(phi.lhs(), tr);
    if (k == StlKind::not_) {
        return aux_not(lhs);
    }
    if (k == StlKind::next) {
        // the first sample at the time of the shift, within tolerance
        std::size_t first = 0;
        while (first < m && !(tr.t[first] >= phi.from() || within_tol(tr.t[first], phi.from()))) {
            ++first;
        }
        Bools res(m, 0);
        for (std::size_t i = first; i < m; ++i) {
            res[i - first] = lhs[i];
        }
        return res;
    }
    // F and G are until with true on the left
    if (k == StlKind::finally) {
        return aux_until(Bools(m, 1), lhs, tr.t, phi.from(), phi.to());
    }
    if (k == StlKind::globally) {
        return aux_not(aux_until(Bools(m, 1), aux_not(lhs), tr.t, phi.from(), phi.to()));
    }
    // the operators of two formulas
    const Bools rhs = aux_recursive(phi.rhs(), tr);
    if (k == StlKind::and_ || k == StlKind::or_) {
        for (std::size_t i = 0; i < m; ++i) {
            lhs[i] = k == StlKind::and_ ? lhs[i] && rhs[i] : lhs[i] || rhs[i];
        }
        return lhs;
    }
    if (k == StlKind::until) {
        return aux_until(lhs, rhs, tr.t, phi.from(), phi.to());
    }
    if (k != StlKind::release) {
        CORA_FAIL(Error::not_supported, "the formula has a node of an unknown kind");
    }
    Bools res = aux_not(aux_until(aux_not(lhs), aux_not(rhs), tr.t, phi.from(), phi.to()));
    // the samples whose window ends beyond the trace do not satisfy it
    std::size_t idx = 0;
    while (idx < m && !(tr.t[idx] >= phi.to())) {
        ++idx;
    }
    const std::size_t count = idx;
    for (std::size_t i = m - count; i < m; ++i) {
        res[i] = 0;
    }
    return res;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Stl::model_check_trace are wrong.
/// Raises for a value that is NaN: every comparison with it is false, so its negation true.
/// The times since the first sample, on which the windows are read.
std::vector<double> aux_since_first(std::vector<double> t) {
    for (std::size_t i = t.size(); i-- > 0;) {
        t[i] -= t[0];
    }
    return t;
}

void aux_check_trace(const Tensor &x) {
    if (x.isnan().any(0).any(0).item() != 0) {
        CORA_FAIL(Error::reach_set_explosion, std::string("the trace has NaN entries"));
    }
}

void aux_check_inputs(const std::vector<double> &t) {
    // only uniformly sampled traces
    if (t.size() >= 2) {
        double lo = INFINITY, hi = -INFINITY;
        for (std::size_t i = 1; i < t.size(); ++i) {
            lo = std::min(lo, t[i] - t[i - 1]);
            hi = std::max(hi, t[i] - t[i - 1]);
        }
        if (!(std::abs(lo - hi) <= machine_eps())) {
            CORA_FAIL(Error::not_supported,
                      std::string("only uniformly sampled traces are supported"));
        }
        if (!(lo > 0)) {
            CORA_FAIL(Error::wrong_value, std::string("the times of the trace must increase"));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Stl::model_check_trace(const Tensor &x, const std::vector<double> &t) const {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(t);
    }

    // 1. the trace as a matrix, one row per time
    const StlTrace tr = priv_trace(*this, x, aux_since_first(t));
    aux_check_trace(x);
    // 2. the values of the formula at the samples, the first is the verdict
    return aux_recursive(*this, tr)[0] != 0;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
