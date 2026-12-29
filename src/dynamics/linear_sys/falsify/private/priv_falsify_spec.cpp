// priv_falsify_spec - the specifications, the convergence test and the run of a falsification
//
// A specification is a window of time and halfspaces a y <= b, normalized to |a| = 1; the run of a
// solution is its initial state and the input pieces of the merged grid.
//
// Syntax:
//           FalsifySpec s = priv_falsify_spec(spec, t_start, t_final);
//           bool done = priv_check_convergence(y);
//           FalsifyRun run = priv_falsify_run(sys, problem, z, N);
//
// See also: priv_falsify_solve

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: global/functions/helper/dynamics/falsify/preprocessFalsify.m
// CORA: global/functions/helper/dynamics/falsify/checkConvergence.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "dynamics/linear_sys/falsify/private/priv_falsify.h"
#include "sets/polytope/private/priv.h"
#include "specification/stl/private/priv_encode_milp.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;
using namespace cora::specification;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The specifications ------------------------------------------------------------------------------

/// The polytope of the set of a specification: held, converted, or the hull of the vertices.
Polytope aux_polytope(const Set &S) {
    if (S.is<Polytope>()) {
        return S.as<Polytope>();
    }
    if (S.is<Interval>()) {
        return Polytope(S.as<Interval>());
    }
    if (S.is<Zonotope>()) {
        return Polytope(S.as<Zonotope>());
    }
    // any other bounded set by its vertices
    return Polytope(S->vertices());
}

/// The rows of A y <= b, and of the two sides of an equality, normalized.
void aux_rows(std::vector<FalsifyRow> &out, const Tensor &A, const Tensor &b, double sign) {
    if (A.numel() == 0) {
        return;
    }
    const std::vector<double> a = A.data(), bb = b.data();
    const auto d = size_t(A.shape().back());
    for (size_t k = 0; k < bb.size(); ++k) {
        double norm = 0;
        for (size_t j = 0; j < d; ++j) {
            norm += a[k * d + j] * a[k * d + j];
        }
        norm = std::sqrt(norm);
        if (norm == 0) {
            continue;
        }
        FalsifyRow row;
        for (size_t j = 0; j < d; ++j) {
            row.a.push_back(sign * a[k * d + j] / norm);
        }
        row.b = sign * bb[k] / norm;
        out.push_back(std::move(row));
    }
}


// The convergence ---------------------------------------------------------------------------------

/// The estimate of the limit of the sequence y (its last point extrapolated by the ratios).
double aux_limit(const std::vector<double> &y) {
    const size_t n = y.size();
    if (n < 3) {
        return 0;
    }
    std::vector<double> d(n - 1);
    for (size_t i = 0; i + 1 < n; ++i) {
        d[i] = y[i + 1] - y[i];
    }
    if (std::any_of(d.begin(), d.end(), [](double v) { return v > 0; })) {
        return *std::min_element(y.begin(), y.end());
    }
    // the ratios of consecutive differences
    std::vector<double> a;
    for (size_t i = 1; i < d.size(); ++i) {
        a.push_back(d[i] / d[i - 1]);
    }
    const double eps = machine_eps();
    if (std::all_of(a.begin(), a.end(), [&](double v) { return v > 1 - eps; })) {
        return 0;
    }
    // the ratios below one, weighted by their position
    std::vector<double> kept;
    for (const double v : a) {
        if (v < 1 - eps) {
            kept.push_back(v);
        }
    }
    double total = 0, weighted = 0;
    for (size_t i = 0; i < kept.size(); ++i) {
        total += double(i + 1);
    }
    for (size_t i = 0; i < kept.size(); ++i) {
        weighted += kept[i] * double(i + 1) / total;
    }
    return y[n - 2] + d.back() / (1 - weighted);
}


/// The differences of consecutive values.
std::vector<double> aux_differences(const std::vector<double> &y) {
    std::vector<double> d(y.size() - 1);
    for (size_t i = 0; i + 1 < y.size(); ++i) {
        d[i] = y[i + 1] - y[i];
    }
    return d;
}

/// The estimated limits of the prefixes of y of length 3, 4, ...
std::vector<double> aux_limits(const std::vector<double> &y) {
    std::vector<double> l;
    for (size_t i = 3; i <= y.size(); ++i) {
        l.push_back(aux_limit(std::vector<double>(y.begin(), y.begin() + std::ptrdiff_t(i))));
    }
    return l;
}

/// Whether the limits stopped falling, or are positive with one of them below zero.
bool aux_limits_stalled(const std::vector<double> &l) {
    bool rising = false, below = false;
    for (size_t i = 0; i + 1 < l.size(); ++i) {
        rising = rising || l[i + 1] - l[i] >= 0;
    }
    for (const double v : l) {
        below = below || v < 0;
    }
    return rising || (l.back() > 0 && below);
}


// The formulas ------------------------------------------------------------------------------------

/// A logic specification: its formula, over the horizon.
FalsifySpec aux_formula(const Specification &spec, double t_start, double t_final) {
    if (spec.time()) {
        CORA_FAIL(Error::not_supported,
                  std::string("a formula has its own windows; with_time is not read"));
    }
    const Stl &phi = spec.formula();
    if (phi.maximum_time() > (t_final - t_start) * (1 + numerics::kStepCount)) {
        CORA_FAIL(Error::wrong_value, "the formula looks beyond the horizon: " + phi.to_string());
    }
    return {false, t_start, t_final, {}, phi};
}


/// The outputs (row by row) of a run at the equal times, counted from the start.
struct Samples {
    std::vector<double> y, t;
    std::size_t q = 0;
};

/// The samples of the run at the times t_start + k step.
Samples aux_samples(double t_start, double step, const std::vector<double> &times,
                    const std::vector<double> &ys) {
    Samples out;
    out.q = times.empty() ? 0 : ys.size() / times.size();
    for (std::size_t i = 0; i < times.size(); ++i) {
        const double k = double(out.t.size());
        if (std::abs(times[i] - t_start - k * step) <= numerics::kStepCount * step) {
            out.y.insert(out.y.end(), ys.begin() + std::ptrdiff_t(i * out.q),
                         ys.begin() + std::ptrdiff_t((i + 1) * out.q));
            out.t.push_back(k * step);
        }
    }
    return out;
}

/// The least robustness of the formulas; one that reads beyond the samples has none.
CORA_FROM_NUMBERS double aux_least_formula(const std::vector<FalsifySpec> &specs, double step,
                                           const Samples &s) {
    double least = std::numeric_limits<double>::infinity();
    for (const FalsifySpec &spec : specs) {
        if (!spec.formula) {
            continue;
        }
        // the samples up to the latest time of the formula
        const auto need = std::size_t(priv_milp_samples(*spec.formula, step));
        if (need <= s.t.size()) {
            const Tensor x =
                Tensor::from_data({s.y.begin(), s.y.begin() + std::ptrdiff_t(need * s.q)},
                                  Shape{int64_t(need), int64_t(s.q)});
            const std::vector<double> t(s.t.begin(), s.t.begin() + std::ptrdiff_t(need));
            least = std::min(least, spec.formula->robustness(x, t));
        }
    }
    return least;
}


// The run -----------------------------------------------------------------------------------------

/// The halfspaces of the polytope of a set, an equality as two.
std::vector<FalsifyRow> aux_all_rows(const Set &S) {
    const Polytope::Constraints C = aux_polytope(S).constraints();
    std::vector<FalsifyRow> rows;
    aux_rows(rows, C.A, C.b, 1.0);
    aux_rows(rows, C.Ae, C.be, 1.0);
    aux_rows(rows, C.Ae, C.be, -1.0);
    return rows;
}

/// The specification of the window and the normalized rows, with the rows as given.
FalsifySpec aux_spec(const Specification &spec, const TimeSpan &window,
                     std::vector<FalsifyRow> rows) {
    const bool unsafe = spec.type() == SpecType::unsafe_set;
    FalsifySpec out{unsafe, window.first, window.second, std::move(rows)};
    out.set = {sets::priv_host_h(aux_polytope(spec.set()).constraints()), unsafe};
    return out;
}

/// The switching times of the nominal and the variable input over the horizon, sorted.
std::vector<double> aux_cuts(const FalsifyProblem &p, int64_t N) {
    const double T = p.t_final - p.t_start;
    const int64_t K = p.input && p.input->shape().size() > 1 ? p.input->shape()[0] : 1;
    std::vector<double> cuts;
    for (int64_t i = 0; i <= N; ++i) {
        cuts.push_back(p.t_start + T * double(i) / double(N));
    }
    for (int64_t k = 1; k < K; ++k) {
        cuts.push_back(p.t_start + T * double(k) / double(K));
    }
    std::sort(cuts.begin(), cuts.end());
    return cuts;
}

/// The input of each piece of the cuts: the nominal plus the deviation, and the piece starts.
CORA_FROM_NUMBERS FalsifyRun aux_pieces(const LinearSys &sys, const FalsifyProblem &p,
                                        const std::vector<double> &z, int64_t N) {
    const int64_t n = sys.dim(), m = sys.input_dim();
    const double T = p.t_final - p.t_start;
    const int64_t K = p.input && p.input->shape().size() > 1 ? p.input->shape()[0] : 1;
    const std::vector<double> nominal = p.input ? p.input->data() : std::vector<double>();
    const std::vector<double> cuts = aux_cuts(p, N);
    std::vector<double> tu, u;
    for (size_t i = 0; i + 1 < cuts.size(); ++i) {
        if (cuts[i + 1] - cuts[i] <= priv_time_tol(sys, p)) {
            continue;
        }
        // the deviation and nominal input of the piece's midpoint
        const double mid = 0.5 * (cuts[i] + cuts[i + 1]);
        const int64_t s =
            std::clamp<int64_t>(int64_t(std::floor((mid - p.t_start) / T * double(N))), 0, N - 1);
        const int64_t k =
            std::clamp<int64_t>(int64_t(std::floor((mid - p.t_start) / T * double(K))), 0, K - 1);
        tu.push_back(cuts[i]);
        for (int64_t j = 0; j < m; ++j) {
            const double base = nominal.empty() ? 0.0 : nominal[size_t(k * m + j)];
            u.push_back(base + z[size_t(n + s * m + j)]);
        }
    }
    const auto pieces = int64_t(tu.size());
    return {Tensor::from_data(std::vector<double>(z.begin(), z.begin() + n), Shape{n}),
            Tensor::from_data(u, Shape{pieces, m}), Tensor::from_data(tu, Shape{pieces})};
}

} // namespace


// ===========================================  MAIN  =========================================== //

FalsifySpec priv_falsify_spec(const Specification &spec, double t_start, double t_final) {
    // 1. a formula is kept as it is, its windows from the start of the horizon
    if (spec.type() == SpecType::logic) {
        return aux_formula(spec, t_start, t_final);
    }
    // 2. else only safe and unsafe sets are falsified
    if (spec.type() != SpecType::safe_set && spec.type() != SpecType::unsafe_set) {
        CORA_FAIL(Error::not_supported,
                  "the specifications must be safe or unsafe sets or formulas, not custom or "
                  "invariants");
    }
    // 3. the window, the whole horizon if none is given
    const TimeSpan window = spec.time().value_or(TimeSpan{t_start, t_final});
    // 4. the halfspaces of its set, an equality as two
    std::vector<FalsifyRow> rows = aux_all_rows(spec.set());
    // 5. a set without constraints is not falsifiable
    if (rows.empty()) {
        CORA_FAIL(Error::wrong_value, "the set of a specification has no constraints");
    }
    // 6. the specification
    return aux_spec(spec, window, std::move(rows));
}

void priv_falsify_check_dim(const FalsifySpec &spec, int64_t q) {
    // 1. a set has the dimension of the output, a formula at most that many variables
    const bool fits = spec.formula ? int64_t(spec.formula->get_variables().size()) <= q
                                   : int64_t(spec.rows.front().a.size()) == q;
    // 2. else refused
    if (!fits) {
        CORA_FAIL(Error::dimension_mismatch,
                  "a specification must have " + std::to_string(q) + " dimensions, the output's");
    }
}

double priv_falsify_formulas(const std::vector<FalsifySpec> &specs, double t_start, double step,
                             const std::vector<double> &times, const std::vector<double> &ys) {
    // 1. the outputs at the equal times from the start
    const Samples samples = aux_samples(t_start, step, times, ys);
    // 2. each formula on the samples it reads
    return aux_least_formula(specs, step, samples);
}

bool priv_check_convergence(const std::vector<double> &y) {
    // 1. fewer than three optima do not decide
    if (y.size() < 3) {
        return false;
    }
    // 2. the differences of the optima
    const std::vector<double> d = aux_differences(y);
    // 3. an optimum that rose has converged to the least
    if (std::any_of(d.begin(), d.end(), [](double v) { return v > 0; })) {
        return true;
    }
    // 4. a ratio of the last differences above one does not converge yet
    if (d.back() / d[d.size() - 2] > 1) {
        return false;
    }
    // 5. the estimated limits must keep falling, and not cross zero
    return aux_limits_stalled(aux_limits(y));
}

FalsifyRun priv_falsify_run(const LinearSys &sys, const FalsifyProblem &problem,
                            const std::vector<double> &z, int64_t N) {
    // 1. the initial state and the input pieces of the merged grid
    return aux_pieces(sys, problem, z, N);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
