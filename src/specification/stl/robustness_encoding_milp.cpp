// robustness_encoding_milp - the robustness of a formula encoded as a mixed-integer program
//
// The formula is read on the samples x(k dt), k = 0, ..., N - 1, with N dt just beyond its latest
// time: a window [a, b] holds the samples k with a <= k dt <= b (up to 1e-9 of a step) and next[a]
// moves by the samples before a. With the states fixed to a trace, the robustness variable equals
// robustness of that trace, except for a predicate whose unsafe set has several rows (a
// disjunction): outside it, the value is the largest row violation, not the Euclidean distance.
// Each predicate, minimum and maximum is a variable with binaries and a big-M constant M, which
// must exceed the difference of any two values; a smaller M makes the program infeasible.
//
// Syntax:
//           StlMilp E = phi.robustness_encoding_milp(dt);
//           StlMilp E = phi.robustness_encoding_milp(dt, M);
//
// Inputs:
//           dt - the time between the samples, positive
//           M - the big-M constant; optional, default: 1000
//
// Outputs:
//           E - the program (cost zero), the variable of each state, that of the robustness, the
//             names of the state columns and the sample times
//
// See also: robustness, milinprog
//
// References:
//    [1] V. Raman et al., "Model predictive control with signal temporal logic specifications",
//        CDC 2014

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@stl/robustnessEncodingMILP.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/specification/stl.h"
#include "global/priv_milp_builder.h"
#include "specification/stl/private/priv_encode_milp.h"
#include "specification/stl/private/priv_regions.h"
#include "specification/stl/private/priv_trace.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
using cora::detail::MilpAffine;
using cora::detail::MilpBuilder;


// The samples -------------------------------------------------------------------------------------

/// The first sample at or after the time a.
int64_t aux_first(double a, double dt) { return int64_t(std::ceil(a / dt - numerics::kStepCount)); }

/// The last sample at or before the time b.
int64_t aux_last(double b, double dt) { return int64_t(std::floor(b / dt + numerics::kStepCount)); }


// The Encoding ------------------------------------------------------------------------------------

/// The data of one encoding and the variables made so far, one per subformula and sample.
struct Encoder {
    MilpBuilder &B;
    double dt, M;
    const std::vector<std::vector<int>> &states;
    const std::vector<std::string> &names;
    std::map<std::pair<std::string, int64_t>, int> made;

    int64_t samples() const { return int64_t(states.size()); }

    /// The variable of the least or largest of the variables; one variable is itself.
    int extreme(const std::vector<int> &v, bool maximum) {
        if (v.size() == 1) {
            return v.front();
        }
        std::vector<MilpAffine> e;
        e.reserve(v.size());
        for (const int j : v) {
            e.push_back({{{j, 1.0}}, 0.0});
        }
        return B.extreme(e, maximum, M);
    }

    /// The distance of the state at sample k to one unsafe region, negative inside.
    int region(const StlRegion &R, int64_t k) {
        if (R.level) {
            CORA_FAIL(Error::not_supported,
                      std::string("the encoding needs comparisons of linear expressions"));
        }
        std::vector<MilpAffine> rows;
        for (const StlRow &row : R.rows) {
            double len = 0;
            for (const double c : row.c) {
                len += c * c;
            }
            len = std::sqrt(len);
            if (len == 0) {
                CORA_FAIL(Error::not_supported, std::string("a predicate without variables"));
            }
            MilpAffine e{{}, -row.d / len};
            for (std::size_t i = 0; i < row.c.size(); ++i) {
                if (row.c[i] != 0) {
                    e.terms.emplace_back(states[std::size_t(k)][i], row.c[i] / len);
                }
            }
            rows.push_back(std::move(e));
        }
        // one row is its value, several their largest
        if (rows.size() > 1) {
            return B.extreme(rows, true, M);
        }
        const int d = B.add();
        rows.front().terms.emplace_back(d, -1.0);
        B.equal(std::move(rows.front().terms), -rows.front().constant);
        return d;
    }

    /// The least distance of the state at sample k to the unsafe regions of a predicate.
    int predicate(const Stl &phi, int64_t k) {
        const std::vector<StlRegion> regions = priv_unsafe_regions(phi, names);
        if (regions.empty()) {
            CORA_FAIL(Error::not_supported,
                      std::string("a predicate that every state satisfies has no robustness"));
        }
        std::vector<int> v;
        v.reserve(regions.size());
        for (const StlRegion &R : regions) {
            v.push_back(region(R, k));
        }
        return extreme(v, false);
    }

    /// The samples of the window of phi as seen from sample k.
    std::vector<int64_t> window(const Stl &phi, int64_t k) const {
        const int64_t lo = aux_first(phi.from(), dt), hi = aux_last(phi.to(), dt);
        std::vector<int64_t> out;
        for (int64_t i = lo + k; i <= std::min(hi + k, samples() - 1); ++i) {
            out.push_back(i);
        }
        if (out.empty()) {
            CORA_FAIL(Error::wrong_value, "the window of " + phi.to_string() +
                                              " holds no sample; take a smaller time step");
        }
        return out;
    }

    /// until, and as its dual release, at sample k: the best sample i of the window for the right
    /// operand with the left one from k to i.
    int until(const Stl &phi, int64_t k) {
        const bool release = phi.kind() == StlKind::release;
        std::vector<int> over;
        for (const int64_t i : window(phi, k)) {
            std::vector<int> v{value(phi.rhs(), i)};
            for (int64_t j = k; j <= i; ++j) {
                v.push_back(value(phi.lhs(), j));
            }
            over.push_back(extreme(v, release));
        }
        return extreme(over, !release);
    }

    /// The variable of the robustness of phi at sample k.
    int value(const Stl &phi, int64_t k) {
        const std::pair<std::string, int64_t> key{phi.to_string(), k};
        if (const auto it = made.find(key); it != made.end()) {
            return it->second;
        }
        const int v = compute(phi, k);
        made.emplace(key, v);
        return v;
    }

    /// The variable of phi at sample k, made anew.
    int compute(const Stl &phi, int64_t k) {
        if (!phi.temporal()) {
            return predicate(phi, k);
        }
        switch (phi.kind()) {
        case StlKind::and_:
        case StlKind::or_:
            return extreme({value(phi.lhs(), k), value(phi.rhs(), k)}, phi.kind() == StlKind::or_);
        // the operator decides the variables
        case StlKind::next: {
            const int64_t i = k + aux_first(phi.from(), dt);
            if (i >= samples()) {
                CORA_FAIL(Error::wrong_value,
                          "next looks beyond the samples in " + phi.to_string());
            }
            return value(phi.lhs(), i);
        }
        case StlKind::finally:
        case StlKind::globally: {
            std::vector<int> v;
            for (const int64_t i : window(phi, k)) {
                v.push_back(value(phi.lhs(), i));
            }
            return extreme(v, phi.kind() == StlKind::finally);
        }
        case StlKind::until:
        case StlKind::release:
            return until(phi, k);
        default:
            CORA_FAIL(Error::not_supported, "the encoding cannot take " + phi.to_string());
        }
    }
};


// The inputs and states ---------------------------------------------------------------------------

/// Raises unless the step and the big-M constant are positive and finite.
void aux_check_inputs(double dt, double M) {
    if (!(dt > 0 && std::isfinite(dt) && M > 0 && std::isfinite(M))) {
        CORA_FAIL(Error::wrong_value, std::string("dt and M must be positive and finite"));
    }
}

/// The columns, sample times and a free variable per state and sample.
StlMilp aux_free_states(MilpBuilder &B, const Stl &phi, double dt) {
    StlMilp out;
    out.variables = priv_trace_names(phi);
    const int64_t N = priv_milp_samples(phi, dt);
    // a variable per column at every sample
    for (int64_t k = 0; k < N; ++k) {
        out.t.push_back(double(k) * dt);
        out.states.emplace_back();
        for (std::size_t i = 0; i < out.variables.size(); ++i) {
            out.states.back().push_back(B.add());
        }
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int64_t priv_milp_samples(const Stl &phi, double dt) {
    // check inputs
    InputChecks checks;

    // 1. the samples up to the latest time of the formula
    return aux_last(phi.maximum_time(), dt) + 1;
}

int priv_encode_milp(cora::detail::MilpBuilder &B, const Stl &phi, double dt, double M,
                     const std::vector<std::vector<int>> &states,
                     const std::vector<std::string> &names) {
    // check inputs
    InputChecks checks;

    // 1. negations at the predicates, constants removed
    const Stl normal = phi.negation_normal_form().eliminate_true_false();
    // 2. a constant has no robustness
    if (normal.kind() == StlKind::true_ || normal.kind() == StlKind::false_) {
        CORA_FAIL(Error::not_supported, std::string("a constant formula has no robustness"));
    }
    // 3. the variables from the first sample on
    Encoder encoder{B, dt, M, states, names, {}};
    return encoder.value(normal, 0);
}

StlMilp Stl::robustness_encoding_milp(double dt, double M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dt, M);
    }

    // 1. the columns of a trace and a free variable per state and sample
    cora::detail::MilpBuilder B;
    StlMilp out = aux_free_states(B, *this, dt);
    // 2. the rows of the robustness
    out.robustness = priv_encode_milp(B, *this, dt, M, out.states, out.variables);
    out.program = B.program();
    return out;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
