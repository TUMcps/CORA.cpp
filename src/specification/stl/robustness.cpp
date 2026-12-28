// robustness - how robustly a trace satisfies a formula
//
// The formula is brought to negation normal form and its non-temporal parts are numbered; each
// part is a union of safe sets (polytopes of linear comparisons, level sets of the others), which
// is turned into a union of unsafe sets. A sample's robustness for a part is the signed distance to
// the unsafe sets, and the temporal operators take the minimum or maximum over the windows, as
// Definition 2.3 of Sankaranarayanan et al. A trace not uniformly sampled is first interpolated
// linearly on its mean step.
//
// Syntax:
//           double val = phi.robustness(x, t);
//
// Inputs:
//           x - the states of the trace (m, n), one per row
//           t - the times of the trace (m)
//
// Outputs:
//           val - positive if the trace satisfies the formula, negative if it violates it
//
// See also: stl.h
//
// References:
//    [1] S. Sankaranarayanan et al. "Falsification of temporal properties of hybrid systems using
//        the cross-entropy method", HSCC 2012.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       24-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@stl/robustness.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/specification/stl.h"
#include "specification/private/priv_project_polytope.h"
#include "specification/stl/private/priv_regions.h"
#include "specification/stl/private/priv_trace.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// std::max, and NaN if either is NaN (std::max drops a NaN in its second argument).
double aux_max(double a, double b) { return std::isnan(b) ? b : std::max(a, b); }

/// std::min, and NaN if either is NaN (std::min drops a NaN in its second argument).
double aux_min(double a, double b) { return std::isnan(b) ? b : std::min(a, b); }


// The robustness of a point -----------------------------------------------------------------------

/// The robustness of a point for one unsafe region.
double aux_point(const StlRegion &R, const std::vector<std::string> &names, const double *p) {
    const std::size_t n = names.size();
    // a level set: the largest value of its rows
    if (R.level) {
        double val = -kInf;
        for (const StlRow &row : R.rows) {
            double g = 0;
            if (row.linear) {
                for (std::size_t i = 0; i < n; ++i) {
                    g += row.c[i] * p[i];
                }
                g -= row.d;
            } else {
                g = row.sign * (priv_eval(row.e1, names, p) - priv_eval(row.e2, names, p));
            }
            val = aux_max(val, g);
        }
        return val;
    }
    // a polytope: inside, the signed distance to the nearest facet; else the distance to it
    std::vector<double> len(R.rows.size()), off(R.rows.size());
    bool inside = true;
    for (std::size_t k = 0; k < R.rows.size(); ++k) {
        double s = 0, l = 0;
        for (std::size_t i = 0; i < n; ++i) {
            s += R.rows[k].c[i] * p[i], l += R.rows[k].c[i] * R.rows[k].c[i];
        }
        len[k] = std::sqrt(l), off[k] = s - R.rows[k].d;
        inside = inside && off[k] <= machine_eps();
    }
    if (inside) {
        double val = -kInf;
        for (std::size_t k = 0; k < off.size(); ++k) {
            val = aux_max(val, off[k] / len[k]);
        }
        return val;
    }
    // parallel rows form a halfspace: the distance to its facet
    bool halfspace = true;
    for (std::size_t k = 1; k < off.size() && halfspace; ++k) {
        for (std::size_t i = 0; i < n; ++i) {
            if (std::abs(R.rows[k].c[i] / len[k] - R.rows[0].c[i] / len[0]) >
                numerics::kParallelRows) {
                halfspace = false;
            }
        }
    }
    if (halfspace) {
        double val = -kInf;
        for (std::size_t k = 0; k < off.size(); ++k) {
            val = aux_max(val, off[k] / len[k]);
        }
        return val;
    }
    // else the Euclidean distance to the polytope
    std::vector<double> A, b, q, pt(p, p + n);
    for (const StlRow &row : R.rows) {
        A.insert(A.end(), row.c.begin(), row.c.end()), b.push_back(row.d);
    }
    if (!priv_project_polytope(A, b, n, pt, q)) {
        CORA_FAIL(Error::solver_issue, "the quadratic program is infeasible");
    }
    double sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        sum += (pt[i] - q[i]) * (pt[i] - q[i]);
    }
    return std::sqrt(sum);
}


// The trace on a grid -----------------------------------------------------------------------------

/// The trace on a uniform grid of the mean step, interpolated linearly.
StlTrace aux_resample(const StlTrace &tr) {
    const std::size_t m = tr.m;
    double mx = -kInf, sum = 0;
    for (std::size_t i = 1; i < m; ++i) {
        mx = std::max(mx, tr.t[i] - tr.t[i - 1]), sum += tr.t[i] - tr.t[i - 1];
    }
    const double dt = sum / static_cast<double>(m - 1);
    if (m < 2 || std::abs(dt - mx) <= machine_eps()) {
        return tr;
    }
    // the samples in increasing time, the first of equal times
    std::vector<std::size_t> order(m);
    for (std::size_t i = 0; i < m; ++i) {
        order[i] = i;
    }
    // equal times keep their order by the index as a second key
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return tr.t[a] != tr.t[b] ? tr.t[a] < tr.t[b] : a < b;
    });
    std::vector<std::size_t> uniq;
    for (const std::size_t i : order) {
        if (uniq.empty() || tr.t[i] != tr.t[uniq.back()]) {
            uniq.push_back(i);
        }
    }
    if (uniq.size() < 2) {
        CORA_FAIL(Error::wrong_value, "the trace needs two different times");
    }
    // the grid 0:dt:t_end, as MATLAB's colon counts it
    const double tend = tr.t[order.back()];
    std::size_t count = static_cast<std::size_t>(std::floor(tend / dt));
    if ((static_cast<double>(count) + 1) * dt <=
        tend + 3 * machine_eps() * std::max(std::abs(tend), dt)) {
        ++count;
    }
    StlTrace out;
    out.m = count + 1, out.n = tr.n, out.names = tr.names;
    for (std::size_t k = 0; k < out.m; ++k) {
        const double tq = std::min(static_cast<double>(k) * dt, tend);
        out.t.push_back(tq);
        // the segment of tq, the end segments extrapolate
        std::size_t s = 0;
        while (s + 2 < uniq.size() && tr.t[uniq[s + 1]] <= tq) {
            ++s;
        }
        const double t0 = tr.t[uniq[s]], t1 = tr.t[uniq[s + 1]];
        for (std::size_t j = 0; j < tr.n; ++j) {
            const double y0 = tr.row(uniq[s])[j], y1 = tr.row(uniq[s + 1])[j];
            out.x.push_back(y0 + (tq - t0) * ((y1 - y0) / (t1 - t0)));
        }
    }
    return out;
}


// The temporal operators --------------------------------------------------------------------------

using Row1 = std::vector<double>;

/// The robustness of a temporal formula at every sample.
Row1 aux_logic(const Stl &phi, const std::vector<Row1> &r, const std::vector<double> &time,
               int depth) {
    if (!phi.temporal()) {
        return r[static_cast<std::size_t>(phi.id() - 1)];
    }
    const StlKind k = phi.kind();
    if (k == StlKind::not_) {
        CORA_FAIL(Error::not_supported, "a negation of a temporal operator");
    }
    Row1 r1 =
        aux_logic(phi.lhs(), r, time, k == StlKind::and_ || k == StlKind::or_ ? depth : depth + 1);
    const std::size_t m = r1.size();
    if (k == StlKind::and_ || k == StlKind::or_) {
        const Row1 r2 = aux_logic(phi.rhs(), r, time, depth);
        for (std::size_t i = 0; i < m; ++i) {
            r1[i] = k == StlKind::and_ ? aux_min(r1[i], r2[i]) : aux_max(r1[i], r2[i]);
        }
        return r1;
    }
    Row1 res(m, -kInf);
    if (k == StlKind::next) {
        // the samples from the time of the shift on, then -inf
        std::size_t out = 0;
        for (std::size_t i = 0; i < m; ++i) {
            if (time[i] >= phi.from()) {
                res[out++] = r1[i];
            }
        }
        return res;
    }
    const bool two = k == StlKind::until || k == StlKind::release;
    Row1 r2;
    if (two) {
        r2 = aux_logic(phi.rhs(), r, time, depth + 1);
    }
    if (k == StlKind::release) {
        for (std::size_t i = 0; i < m; ++i) {
            r1[i] = -r1[i], r2[i] = -r2[i];
        }
    }
    std::vector<std::size_t> index;
    for (std::size_t i = 0; i < m; ++i) {
        if (time[i] >= phi.from() && time[i] <= phi.to()) {
            index.push_back(i);
        }
    }
    // the window slides one sample per start sample cnt; below the top level only the first counts
    for (std::size_t cnt = 0; !index.empty() && index.front() < m; ++cnt) {
        index.erase(
            std::remove_if(index.begin(), index.end(), [&](std::size_t i) { return i >= m; }),
            index.end());
        if (k == StlKind::finally || k == StlKind::globally) {
            double v = k == StlKind::finally ? -kInf : kInf;
            for (const std::size_t i : index) {
                v = k == StlKind::finally ? aux_max(v, r1[i]) : aux_min(v, r1[i]);
            }
            res[cnt] = v;
        } else {
            // until: the best witness of the right operand with the left one holding up to it
            for (const std::size_t i : index) {
                double low = r2[i];
                for (std::size_t j = cnt; j <= i; ++j) {
                    low = aux_min(low, r1[j]);
                }
                res[cnt] = aux_max(res[cnt], low);
            }
        }
        for (std::size_t &i : index) {
            ++i;
        }
        if (depth == 0) {
            break;
        }
    }
    if (k == StlKind::release) {
        for (double &v : res) {
            if (!std::isinf(v)) {
                v = -v;
            }
        }
    }
    return res;
}

} // namespace


// ===========================================  MAIN  =========================================== //

double Stl::robustness(const Tensor &x, const std::vector<double> &t) const {
    // check inputs
    InputChecks checks;

    // 1. the trace as a matrix
    const StlTrace tr0 = priv_trace(*this, x, t);
    // 2. negation normal form, predicates numbered
    const auto [phi, preds] = negation_normal_form().assign_identifiers();
    // 3. the unsafe regions of each predicate
    std::vector<std::vector<StlRegion>> sets;
    // 4. the regions of each predicate
    for (const Stl &pred : preds) {
        sets.push_back(priv_unsafe_regions(pred, tr0.names));
    }
    // 5. resample the trace
    const StlTrace tr = aux_resample(tr0);
    // 6. the robustness of each predicate at each sample
    std::vector<Row1> r(preds.size(), Row1(tr.m));
    // 7. the least distance to the unsafe regions, at each sample
    for (std::size_t j = 0; j < preds.size(); ++j) {
        for (std::size_t i = 0; i < tr.m; ++i) {
            double val = kInf;
            for (const StlRegion &R : sets[j]) {
                val = aux_min(val, aux_point(R, tr.names, tr.row(i)));
            }
            r[j][i] = val;
        }
    }
    // 8. the robustness of the formula
    return aux_logic(phi, r, tr.t, 0)[0];
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
