// gradient_robustness - the smooth robustness of a trace and its gradient
//
// The formula is brought to negation normal form and its predicates are numbered; each predicate is
// a union of unsafe polytopes, and a sample's value is the softmin over them of the softmax of the
// normalized halfspaces a x - b of each. The temporal operators take softmin and softmax over their
// windows instead of the least and greatest value, as Pant et al. The value is differentiable in
// the states and near the robustness where the values differ by much more than one; it is not the
// robustness itself (for a predicate with several halfspaces not a distance either). The softmax
// is the mean weighted by the exponentials; a window without samples is -inf and drops out of a
// softmax. The gradient is accumulated backwards through the operators.
// Raises Error::not_supported for a nonlinear predicate or a negated temporal operator.
//
// Syntax:
//           auto [val, grad] = phi.gradient_robustness(x, t);
//
// Inputs:
//           x - the states of the trace (m, n), one per row
//           t - the times of the trace (m); the samples are used as they are
//
// Outputs:
//           val - the smooth robustness at the first time
//           grad - its gradient with respect to the states (m, n)
//
// See also: robustness.cpp
//
// References:
//    [1] Y. V. Pant, H. Abbas, R. Mangharam, "Smooth operator: control using the smooth robustness
//        of temporal logic", CCTA 2017

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@stl/gradientRobustness.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/stl.h"
#include "specification/stl/private/priv_regions.h"
#include "specification/stl/private/priv_trace.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

using Values = std::vector<double>;

/// The values of a subformula at every sample, and the pass that adds d val / d x of the adjoints
/// of those values to the gradient.
struct Part {
    Values value;
    std::function<void(const Values &adjoint)> back;
};

/// A smooth extremum of some values and its derivative by each of them.
struct Soft {
    double value = -kInf;
    Values weight;
};

/// The softmax: the mean weighted by exp(v); a value of -inf has weight zero.
Soft aux_softmax(const Values &v) {
    Soft out{-kInf, Values(v.size(), 0.0)};
    double top = -kInf;
    for (const double a : v) {
        top = std::isnan(a) ? a : std::max(top, a);
    }
    if (top == -kInf) {
        return out;
    }
    double sum = 0, mean = 0;
    for (std::size_t i = 0; i < v.size(); ++i) {
        out.weight[i] = v[i] == -kInf ? 0.0 : std::exp(v[i] - top);
        sum += out.weight[i];
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        out.weight[i] /= sum;
        mean += out.weight[i] == 0 ? 0.0 : out.weight[i] * v[i];
    }
    out.value = mean;
    for (std::size_t i = 0; i < v.size(); ++i) {
        out.weight[i] *= out.weight[i] == 0 ? 0.0 : 1 + v[i] - mean;
    }
    return out;
}

/// The softmin, -softmax(-v); with a value of -inf it is -inf.
Soft aux_softmin(Values v) {
    if (std::find(v.begin(), v.end(), -kInf) != v.end()) {
        return {-kInf, Values(v.size(), 0.0)};
    }
    for (double &a : v) {
        a = -a;
    }
    Soft out = aux_softmax(v);
    out.value = -out.value;
    return out;
}


// The Predicates ----------------------------------------------------------------------------------

/// A predicate at every sample, with its gradient by the state of that sample.
Part aux_predicate(const std::vector<StlRegion> &regions, const StlTrace &tr, Values &grad) {
    // the normalized halfspaces of every region
    for (const StlRegion &R : regions) {
        if (R.level) {
            CORA_FAIL(Error::not_supported, std::string("the gradient needs linear predicates"));
        }
    }
    // the value and its slope by the state, sample by sample
    const std::size_t m = tr.m, n = tr.n;
    Part out{Values(m, -kInf), {}};
    Values slope(m * n, 0.0);
    // each sample: the softmin over the regions of the softmax of their halfspaces
    for (std::size_t i = 0; i < m; ++i) {
        Values value;
        std::vector<Values> slopes;
        for (const StlRegion &R : regions) {
            Values h;
            std::vector<Values> a;
            for (const StlRow &row : R.rows) {
                double len = 0, s = -row.d;
                for (std::size_t k = 0; k < n; ++k) {
                    len += row.c[k] * row.c[k];
                    s += row.c[k] * tr.row(i)[k];
                }
                len = std::sqrt(len);
                len = len > 0 ? len : 1.0;
                h.push_back(s / len);
                a.push_back(row.c);
                for (double &v : a.back()) {
                    v /= len;
                }
            }
            // the smooth distance to the region
            const Soft in = aux_softmax(h);
            Values g(n, 0.0);
            for (std::size_t r = 0; r < h.size(); ++r) {
                for (std::size_t k = 0; k < n; ++k) {
                    g[k] += in.weight[r] * a[r][k];
                }
            }
            value.push_back(in.value);
            slopes.push_back(g);
        }
        // the smooth least distance over the regions
        const Soft over = aux_softmin(value);
        out.value[i] = over.value;
        for (std::size_t r = 0; r < value.size(); ++r) {
            for (std::size_t k = 0; k < n; ++k) {
                slope[i * n + k] += over.weight[r] * slopes[r][k];
            }
        }
    }
    out.back = [slope = std::move(slope), n, &grad](const Values &adjoint) {
        for (std::size_t i = 0; i < adjoint.size(); ++i) {
            for (std::size_t k = 0; k < n; ++k) {
                grad[i * n + k] += adjoint[i] * slope[i * n + k];
            }
        }
    };
    return out;
}


// The Operators -----------------------------------------------------------------------------------

/// A sample of the result as a smooth extremum: the values of the operands that it reads.
struct Read {
    int operand;        ///< 0: the left one, 1: the right one
    std::size_t sample; ///< the sample of that operand
};

/// The samples of the window [from, to] of the start cnt: those of the first start, moved.
std::vector<std::size_t> aux_window(const Stl &phi, const Values &t, std::size_t cnt) {
    std::vector<std::size_t> out;
    for (std::size_t i = 0; i < t.size(); ++i) {
        if (t[i] >= phi.from() && t[i] <= phi.to() && i + cnt < t.size()) {
            out.push_back(i + cnt);
        }
    }
    return out;
}

/// One step of the recursion: every result is a softmax over witnesses, each the softmin of some
/// values of the operands (one value: itself).
struct Extrema {
    std::vector<std::vector<std::vector<Read>>> witnesses; ///< per sample, per witness
    double sign = 1;                                       ///< of the operands and the result
    bool least = false;                                    ///< softmin over the witnesses
};

/// The witnesses of the operator at every sample.
Extrema aux_extrema(const Stl &phi, const Values &t) {
    const StlKind k = phi.kind();
    const std::size_t m = t.size();
    Extrema out;
    out.witnesses.resize(m);
    out.least = k == StlKind::and_ || k == StlKind::globally;
    out.sign = k == StlKind::release ? -1 : 1;
    std::size_t shifted = 0;
    for (std::size_t c = 0; c < m; ++c) {
        std::vector<std::vector<Read>> &w = out.witnesses[c];
        if (k == StlKind::and_ || k == StlKind::or_) {
            w = {{{0, c}}, {{1, c}}};
        } else if (k == StlKind::next) {
            // the samples from the time of the shift on
            while (shifted < m && !(t[shifted] >= phi.from())) {
                ++shifted;
            }
            if (shifted < m) {
                w = {{{0, shifted++}}};
            }
        } else {
            for (const std::size_t i : aux_window(phi, t, c)) {
                if (k == StlKind::finally || k == StlKind::globally) {
                    w.push_back({{0, i}});
                    continue;
                }
                // until and release: the right operand at i, the left one from the start up to i
                std::vector<Read> one{{1, i}};
                for (std::size_t j = c; j < i; ++j) {
                    one.push_back({0, j});
                }
                w.push_back(std::move(one));
            }
        }
    }
    return out;
}


// The Recursion -----------------------------------------------------------------------------------

/// The node of a formula over the nodes of its predicates.
Part aux_logic(const Stl &phi, const std::vector<Part> &preds, const Values &t) {
    if (!phi.temporal()) {
        return preds[static_cast<std::size_t>(phi.id() - 1)];
    }
    const StlKind k = phi.kind();
    if (k == StlKind::not_) {
        CORA_FAIL(Error::not_supported, std::string("a negation of a temporal operator"));
    }
    // the operands
    const bool two =
        k == StlKind::and_ || k == StlKind::or_ || k == StlKind::until || k == StlKind::release;
    // one or two operands
    std::vector<Part> in{aux_logic(phi.lhs(), preds, t)};
    if (two) {
        in.push_back(aux_logic(phi.rhs(), preds, t));
    }

    // the values: softmax (softmin) over the witnesses, each a softmin of its values
    const Extrema e = aux_extrema(phi, t);
    const std::size_t m = t.size();
    Part out{Values(m, -kInf), {}};
    struct Taken {
        std::vector<Soft> inner;
        Soft outer;
    };
    std::vector<Taken> taken(m);
    // the weights are kept for the way back
    for (std::size_t c = 0; c < m; ++c) {
        Values best;
        for (const std::vector<Read> &w : e.witnesses[c]) {
            Values v;
            for (const Read &r : w) {
                v.push_back(e.sign * in[std::size_t(r.operand)].value[r.sample]);
            }
            taken[c].inner.push_back(w.size() == 1 ? Soft{v[0], {1.0}} : aux_softmin(v));
            best.push_back(taken[c].inner.back().value);
        }
        if (best.empty()) {
            continue;
        }
        taken[c].outer = best.size() == 1 ? Soft{best[0], {1.0}}
                         : e.least        ? aux_softmin(best)
                                          : aux_softmax(best);
        const double v = taken[c].outer.value;
        out.value[c] = std::isinf(v) ? v : e.sign * v;
    }
    // backwards, the derivative: the two signs cancel
    out.back = [in = std::move(in), e, taken = std::move(taken)](const Values &adjoint) {
        std::vector<Values> down(in.size(), Values(adjoint.size(), 0.0));
        for (std::size_t c = 0; c < adjoint.size(); ++c) {
            for (std::size_t w = 0; w < e.witnesses[c].size() && adjoint[c] != 0; ++w) {
                for (std::size_t r = 0; r < e.witnesses[c][w].size(); ++r) {
                    const Read &read = e.witnesses[c][w][r];
                    down[std::size_t(read.operand)][read.sample] +=
                        adjoint[c] * taken[c].outer.weight[w] * taken[c].inner[w].weight[r];
                }
            }
        }
        for (std::size_t i = 0; i < in.size(); ++i) {
            in[i].back(down[i]);
        }
    };
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<double, Tensor> Stl::gradient_robustness(const Tensor &x,
                                                   const std::vector<double> &t) const {
    // check inputs
    InputChecks checks;

    // 1. the trace as a matrix
    const StlTrace tr = priv_trace(*this, x, t);
    // 2. negation normal form, predicates numbered
    const auto [phi, preds] = negation_normal_form().assign_identifiers();
    // 3. every predicate at every sample
    Values grad(tr.m * tr.n, 0.0);
    std::vector<Part> nodes;
    // 4. its softmin over the unsafe sets
    for (const Stl &pred : preds) {
        nodes.push_back(aux_predicate(priv_unsafe_regions(pred, tr.names), tr, grad));
    }
    // 5. the operators of the formula
    const Part root = aux_logic(phi, nodes, tr.t);
    // 6. the derivative of the value at the first time
    Values adjoint(tr.m, 0.0);
    adjoint[0] = 1;
    root.back(adjoint);
    // 7. the value and the gradient
    const Shape shape{static_cast<int64_t>(tr.m), static_cast<int64_t>(tr.n)};
    return {root.value[0], Tensor::like(x, grad, shape)};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
