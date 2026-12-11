// priv_identify - the identification of models linear in their coefficients, x+ = Theta phi(x, u)
//
// The templates are expressions (cora/global/expr.h), evaluated on whole batches of points; their
// derivatives by the states are taken once. A run steps all candidates and all trajectories at
// once (R, M, .); the fit carries the sensitivities S = dx/dTheta along the run: S+ = E(phi) +
// Theta J_phi S for a step (E(phi) the derivative of Theta phi by Theta), the same through the four
// stages of a Runge-Kutta step [2], and through the window of past outputs of an ARX model. Sparse
// regression is the sequentially thresholded least squares of SINDy [1]; its support is refined
// by the decomposition of every rank on the support. The nested templates are fit by
// Levenberg-Marquardt with the derivatives of the expressions by their coefficients.
//
// Syntax:
//           Templates phi = priv_templates(basis, n, m);
//           Tensor theta = priv_run_fit(theta0, run, data, 100);
//
// Inputs:
//           basis - the kind of templates
//           run - the model
//           data - the measured runs
//
// Outputs:
//           phi - the templates
//           theta - a fit Theta (r, q)
//
// See also: identify
//
// References:
//    [1] S. L. Brunton, J. L. Proctor, J. N. Kutz. "Discovering governing equations from data by
//        sparse identification of nonlinear dynamical systems", PNAS 113(15), 2016, pp. 3932-3937.
//    [2] J. C. Butcher. "Numerical methods for ordinary differential equations", Wiley, 2016.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Laura Luetzow
// CORA: contDynamics/@nonlinearSysDT/private/priv_identifyDMD.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_identifyOpt.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_identifySparse.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_identifyNested.m
// CORA: global/classes/@trajectory/computeError.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys_dt/private/priv_identify.h"
#include "cora/cont_dynamics/algorithms/nested.h"
#include "cora/cont_dynamics/algorithms/nonlinear_identify.h"
#include "cora/cont_dynamics/algorithms/simulation_fit.h"
#include "cora/cont_dynamics/algorithms/sparse.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/global/error.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The variables of the rows x (..., n) and u (..., m), one tensor (...) each.
std::vector<Tensor> aux_variables(const Tensor &x, const std::optional<Tensor> &u) {
    std::vector<Tensor> vars;
    vars.reserve(std::size_t(x.shape().back()) + (u ? std::size_t(u->shape().back()) : 0));
    const int last = int(x.ndim()) - 1;
    for (int64_t j = 0; j < x.shape().back(); ++j) {
        vars.push_back(x.slice(last, j, j + 1).squeeze(last));
    }
    if (u) {
        for (int64_t j = 0; j < u->shape().back(); ++j) {
            vars.push_back(u->slice(last, j, j + 1).squeeze(last).broadcast_to(vars[0].shape()));
        }
    }
    return vars;
}

/// The values of exprs at vars, stacked along a new last axis; a zero stays a zero.
Tensor aux_stack(const std::vector<Expr> &exprs, const std::vector<Tensor> &vars) {
    const Tensor zero = vars[0].zeros_like();
    std::vector<Expr> nonzero;
    for (const Expr &e : exprs) {
        if (!e.is_zero()) {
            nonzero.push_back(e);
        }
    }
    const std::vector<Tensor> values = Expr::eval_tensor(nonzero, vars);
    std::vector<Tensor> parts;
    parts.reserve(exprs.size());
    std::size_t next = 0;
    for (const Expr &e : exprs) {
        parts.push_back(e.is_zero() ? zero : values[next++].broadcast_to(zero.shape()));
    }
    return Tensor::stack(parts, int(zero.ndim()));
}

/// E(phi): the derivative of Theta phi by the entries of Theta (r, q), (..., r, r q).
Tensor aux_unit(const Tensor &phi, int64_t r) {
    Shape shape = phi.shape();
    const int64_t q = shape.back();
    std::vector<int64_t> lead(shape.begin(), shape.end() - 1);
    std::vector<int64_t> expanded = lead, out = lead;
    expanded.insert(expanded.end(), {1, 1, q});
    out.insert(out.end(), {r, r * q});
    std::vector<int64_t> eye(lead.size(), 1);
    eye.insert(eye.end(), {r, r, 1});
    return phi.eye_like(r)
        .reshape(Shape(eye))
        .multiply(phi.reshape(Shape(expanded)))
        .reshape(Shape(out));
}

/// The rows (..., q) of the templates times Theta (..., r, q): (..., r).
Tensor aux_apply(const Tensor &phi, const Tensor &theta) {
    return phi.expand_dims(int(phi.ndim()) - 1)
        .matmul(theta.matrix_transpose())
        .squeeze(int(phi.ndim()) - 1);
}

/// The inputs of time point k (M, m), the last one held where the inputs end; none without.
std::optional<Tensor> aux_input(const PrivData &data, int64_t k) {
    if (!data.u) {
        return std::nullopt;
    }
    const int64_t last = std::min(k, data.u->shape()[1] - 1);
    return data.u->slice(1, last, last + 1).squeeze(1);
}

/// The inputs u(k - p .. k) of an ARX model, oldest first (M, (p + 1) m); none without.
std::optional<Tensor> aux_window(const PrivData &data, int64_t k, int64_t p) {
    if (!data.u) {
        return std::nullopt;
    }
    const int64_t M = data.u->shape()[0], m = data.u->shape()[2];
    return data.u->slice(1, k - p, k + 1).reshape(Shape{M, (p + 1) * m});
}

/// The number of time points a run predicts: those with an input where the model reads one.
int64_t aux_points(const PrivRun &run, const PrivData &data) {
    const int64_t K = data.x.shape()[1];
    if (run.model == PrivModel::arx && data.u) {
        return std::min(K, data.u->shape()[1]);
    }
    return K;
}

/// The residual of a prediction (..., r) and the measurement (M, r): 0 where nothing is measured.
Tensor aux_residual(const Tensor &prediction, const Tensor &measured) {
    const Tensor d = prediction - measured;
    return Tensor::where(measured.isnan(), d.zeros_like(), d);
}

/// One step of x' = Theta phi(x, u) by the classical Runge-Kutta method, with the sensitivities.
struct Stage {
    Tensor x, S;
};
Stage aux_runge_kutta(const PrivRun &run, const Tensor &theta, const Tensor &x, const Tensor &S,
                      const std::optional<Tensor> &u, bool sensitivities) {
    const double h = run.dt;
    const int64_t r = theta.shape()[theta.ndim() - 2];
    // the right-hand side and its sensitivity at x + a k (S + a dk)
    const auto rhs = [&](const Tensor &at, const Tensor &dat) {
        const Tensor phi = run.phi(at, u);
        Stage s{aux_apply(phi, theta), Tensor()};
        if (sensitivities) {
            s.S = aux_unit(phi, r) + theta.matmul(run.phi.jacobian(at, u)).matmul(dat);
        }
        return s;
    };
    const Stage k1 = rhs(x, S);
    const Stage k2 = rhs(x + k1.x * (h / 2), sensitivities ? S + k1.S * (h / 2) : S);
    const Stage k3 = rhs(x + k2.x * (h / 2), sensitivities ? S + k2.S * (h / 2) : S);
    const Stage k4 = rhs(x + k3.x * h, sensitivities ? S + k3.S * h : S);
    Stage next{x + (k1.x + k2.x * 2 + k3.x * 2 + k4.x) * (h / 6), Tensor()};
    if (sensitivities) {
        next.S = S + (k1.S + k2.S * 2 + k3.S * 2 + k4.S) * (h / 6);
    }
    return next;
}

/// The step of a run of the state x (..., n) with the input u (none for an ARX model, which reads
/// its window): the next state, with its sensitivity if S is defined.
Stage aux_step(const PrivRun &run, const Tensor &theta, const Tensor &x, const Tensor &S,
               const std::optional<Tensor> &u) {
    const bool sensitivities = S.defined();
    const int64_t r = theta.shape()[theta.ndim() - 2];
    if (run.model == PrivModel::continuous) {
        return aux_runge_kutta(run, theta, x, S, u, sensitivities);
    }
    const Tensor phi = run.phi(x, u);
    Stage next{aux_apply(phi, theta), Tensor()};
    if (sensitivities) {
        next.S = aux_unit(phi, r) + theta.matmul(run.phi.jacobian(x, u)).matmul(S);
    }
    return next;
}

/// The 36 nested templates: g1(z1) alone, then op(g1(z1), g2(z2)) with op in {+, *}, g in {z, 1/z,
/// sin z, cos z}, in this order.
constexpr int kNestedTemplates = 4 + 2 * 4 * 4;
Expr aux_nested(int t, const Expr &z1, const Expr &z2) {
    const auto g = [](int i, const Expr &z) -> Expr {
        switch (i) {
        case 0:
            return z;
        case 1:
            return Expr(1.0) / z;
        case 2:
            return sin(z);
        default:
            return cos(z);
        }
    };
    if (t < 4) {
        return g(t, z1);
    }
    const int s = t - 4, op = s / 16, j = (s % 16) / 4, k = s % 4;
    return op == 0 ? g(j, z1) + g(k, z2) : g(j, z1) * g(k, z2);
}

/// a' v of the coefficients a and the variables v.
Expr aux_linear_form(const std::vector<Expr> &a, const std::vector<Expr> &v) {
    Expr z = a[0] * v[0];
    for (std::size_t i = 1; i < v.size(); ++i) {
        z = z + a[i] * v[i];
    }
    return z;
}


/// The symbolic states and inputs of the templates: variables 0 .. n-1, then n .. n+m-1.
std::pair<std::vector<Expr>, std::vector<Expr>> aux_symbols(int64_t n, int64_t m) {
    std::vector<Expr> x, u;
    for (int64_t i = 0; i < n; ++i) {
        x.push_back(Expr::var(int(i)));
    }
    for (int64_t j = 0; j < m; ++j) {
        u.push_back(Expr::var(int(n + j)));
    }
    return {std::move(x), std::move(u)};
}

/// The derivatives by the states of every template, template-major.
std::vector<Expr> aux_state_derivatives(const std::vector<Expr> &phi, int64_t n) {
    std::vector<Expr> jacobian;
    for (const Expr &e : phi) {
        for (int64_t j = 0; j < n; ++j) {
            jacobian.push_back(e.diff(int(j)));
        }
    }
    return jacobian;
}

/// The sum of the templates of row i with a coefficient other than zero.
Expr aux_row_sum(const std::vector<double> &values, const std::vector<Expr> &phi, int64_t i,
                 int64_t q) {
    Expr sum(0.0);
    bool first = true;
    for (int64_t j = 0; j < q; ++j) {
        const double c = values[std::size_t(i * q + j)];
        if (c == 0) {
            continue;
        }
        const Expr term = Expr(c) * phi[std::size_t(j)];
        sum = first ? term : sum + term;
        first = false;
    }
    return sum;
}

/// The refusal of a kind of templates that is none of those the basis offers.
void aux_check_kind(const std::string &kind) {
    if (kind != "quad" && kind != "cubic" && kind != "trig" && kind != "all") {
        CORA_FAIL(Error::wrong_value,
                  "identify: basis must be 'quad', 'cubic', 'trig' or 'all', got '" + kind + "'");
    }
}

/// The generator of the templates of a kind: the states (with their cosines and sines for trig),
/// the inputs if they may multiply, the products of the factors, the constant, and the inputs as
/// linear terms.
InputVectorField aux_generator(const std::string &kind, bool affine) {
    return [kind, affine](const std::vector<Expr> &x, const std::vector<Expr> &u) {
        // the factors: the states, their cosines and sines, the inputs if they may multiply
        std::vector<Expr> base = x;
        if (kind == "trig" || kind == "all") {
            for (const Expr &e : x) {
                base.push_back(cos(e));
            }
            for (const Expr &e : x) {
                base.push_back(sin(e));
            }
        }
        if (!affine) {
            base.insert(base.end(), u.begin(), u.end());
        }
        std::vector<Expr> phi = base;
        const std::size_t L = base.size();
        for (std::size_t i = 0; i < L; ++i) {
            for (std::size_t j = i; j < L; ++j) {
                phi.push_back(base[i] * base[j]);
            }
        }
        if (kind == "cubic" || kind == "all") {
            for (std::size_t i = 0; i < L; ++i) {
                for (std::size_t j = i; j < L; ++j) {
                    for (std::size_t k = j; k < L; ++k) {
                        phi.push_back(base[i] * base[j] * base[k]);
                    }
                }
            }
        }
        // the constant, then the inputs as linear terms
        phi.emplace_back(1.0);
        if (affine) {
            phi.insert(phi.end(), u.begin(), u.end());
        }
        return phi;
    };
}

/// The indices of the data points that are finite in every part.
std::vector<int64_t> aux_finite_indices(const std::vector<Tensor> &parts) {
    Tensor finite = parts[0].isfinite().all(1);
    for (std::size_t i = 1; i < parts.size(); ++i) {
        if (parts[i].defined() && parts[i].shape().back() > 0) {
            finite = finite.multiply(parts[i].isfinite().all(1));
        }
    }
    std::vector<int64_t> keep;
    const std::vector<double> flags = finite.data();
    for (std::size_t i = 0; i < flags.size(); ++i) {
        if (flags[i] != 0) {
            keep.push_back(int64_t(i));
        }
    }
    return keep;
}

/// What the errors of the runs and the fit read of the data: the measured states at every time
/// point, the sizes and the number of time points a run predicts.
struct Measured {
    Measured(const PrivRun &run_, const PrivData &data_)
        : run(run_), data(data_), X(data_.x), M(X.shape()[0]), r(X.shape()[2]),
          K(aux_points(run_, data_)) {}

    /// The measured states at time point k (M, r).
    Tensor at(int64_t k) const { return X.slice(1, k, k + 1).squeeze(1); }

    const PrivRun &run;
    const PrivData &data;
    const Tensor &X;
    int64_t M, r, K;
};

/// The inputs of all candidates alike: (R, M, .).
std::optional<Tensor> aux_spread(const std::optional<Tensor> &u, int64_t R, int64_t M) {
    if (!u) {
        return std::nullopt;
    }
    return u->expand_dims(0).broadcast_to(Shape{R, M, u->shape()[1]});
}

/// The squared errors of the candidates of an ARX model: the window of the p past outputs, oldest
/// first (R, M, p r), moves by one output per step.
Tensor aux_arx_errors(const Measured &m, const Tensor &theta, int64_t R) {
    const int64_t p = m.run.order, M = m.M, r = m.r;
    Tensor error = m.X.zeros_like(Shape{R});
    Tensor window =
        m.X.slice(1, 0, p).reshape(Shape{M, p * r}).expand_dims(0).broadcast_to(Shape{R, M, p * r});
    for (int64_t k = p; k < m.K; ++k) {
        const Tensor y =
            aux_step(m.run, theta, window, Tensor(), aux_spread(aux_window(m.data, k, p), R, M)).x;
        error = error + aux_residual(y, m.at(k)).square().sum(2).sum(1);
        window = Tensor::concat({window.slice(2, r, p * r), y}, 2);
    }
    return error;
}

/// The squared errors of the candidates of a system: the states from the first measured one.
Tensor aux_system_errors(const Measured &m, const Tensor &theta, int64_t R) {
    Tensor error = m.X.zeros_like(Shape{R});
    Tensor x = m.at(0).expand_dims(0).broadcast_to(Shape{R, m.M, m.r});
    for (int64_t k = 1; k < m.K; ++k) {
        x = aux_step(m.run, theta, x, Tensor(), aux_spread(aux_input(m.data, k - 1), R, m.M)).x;
        error = error + aux_residual(x, m.at(k)).square().sum(2).sum(1);
    }
    return error;
}

/// The mean over the time points; a run that diverges is never the best.
std::vector<double> aux_mean_errors(const Tensor &error, int64_t K) {
    std::vector<double> errors = (error / double(K)).data();
    for (double &e : errors) {
        if (!std::isfinite(e)) {
            e = std::numeric_limits<double>::infinity();
        }
    }
    return errors;
}

/// The residuals of all predictions and their Jacobian by the entries of Theta.
class FitResiduals {
  public:
    // P is the number of entries of Theta
    FitResiduals(const Measured &m, int64_t q) : m_(m), P_(m.r * q) {}

    Tensor operator()(const Tensor &theta, Tensor *jacobian) const {
        // the residuals of every time point, and the rows of the Jacobian
        std::vector<Tensor> residuals, rows;
        // the window of an ARX model and its sensitivity move by one output per step
        if (m_.run.model == PrivModel::arx) {
            arx(theta, jacobian, residuals, rows);
        } else {
            system(theta, jacobian, residuals, rows);
        }
        // the rows stacked
        if (jacobian) {
            *jacobian = Tensor::concat(rows, 0);
        }
        return Tensor::concat(residuals, 0);
    }

  private:
    void record(const Tensor &prediction, const Tensor &S, int64_t k, Tensor *jacobian,
                std::vector<Tensor> &residuals, std::vector<Tensor> &rows) const {
        // the residual of the time point, and where nothing is measured the Jacobian is 0
        const Tensor y = m_.at(k);
        const Tensor nan = y.isnan();
        residuals.push_back(aux_residual(prediction, y).reshape(Shape{m_.M * m_.r}));
        if (jacobian) {
            rows.push_back(Tensor::where(nan.expand_dims(2), S.zeros_like(), S)
                               .reshape(Shape{m_.M * m_.r, P_}));
        }
    }

    void arx(const Tensor &theta, Tensor *jacobian, std::vector<Tensor> &residuals,
             std::vector<Tensor> &rows) const {
        // the first p outputs are the window, its sensitivity is 0
        const int64_t p = m_.run.order, r = m_.r;
        Tensor window = m_.X.slice(1, 0, p).reshape(Shape{m_.M, p * r});
        Tensor S = m_.X.zeros_like(Shape{m_.M, p * r, P_});
        for (int64_t k = p; k < m_.K; ++k) {
            const Stage y = aux_step(m_.run, theta, window, S, aux_window(m_.data, k, p));
            record(y.x, y.S, k, jacobian, residuals, rows);
            window = Tensor::concat({window.slice(1, r, p * r), y.x}, 1);
            S = Tensor::concat({S.slice(1, r, p * r), y.S}, 1);
        }
    }

    void system(const Tensor &theta, Tensor *jacobian, std::vector<Tensor> &residuals,
                std::vector<Tensor> &rows) const {
        // the state of a system and its sensitivity, from the first measured state
        Stage s{m_.at(0), m_.X.zeros_like(Shape{m_.M, m_.r, P_})};
        for (int64_t k = 1; k < m_.K; ++k) {
            s = aux_step(m_.run, theta, s.x, s.S, aux_input(m_.data, k - 1));
            record(s.x, s.S, k, jacobian, residuals, rows);
        }
    }

    Measured m_;
    int64_t P_;
};


// Sparse regression -------------------------------------------------------------------------------

/// The least-squares coefficients of the columns of target on the given columns of phi, as a row
/// (1, q) of Theta.
Tensor aux_refit(const Tensor &phi, const Tensor &target, const Tensor &unit,
                 const std::vector<int64_t> &cols, int64_t i) {
    const int64_t q = phi.shape()[1];
    if (cols.empty()) {
        return phi.zeros_like(Shape{1, q});
    }
    const Tensor sub = phi.take(cols, 1);
    const Tensor coef = sub.pinv().matmul(target.slice(1, i, i + 1)); // (|cols|, 1)
    return coef.matrix_transpose().matmul(unit.take(cols, 0));
}

/// The support of every row by sequentially thresholded least squares: the coefficients below the
/// threshold leave the support, the rest are fit again.
std::vector<std::vector<int64_t>> aux_sparse_support(const Tensor &phi, const Tensor &target,
                                                     const Tensor &unit, double threshold,
                                                     int iterations) {
    const int64_t q = phi.shape()[1], r = target.shape()[1];
    // every column starts on the support
    std::vector<std::vector<int64_t>> support(static_cast<std::size_t>(r));
    for (int64_t i = 0; i < r; ++i) {
        for (int64_t j = 0; j < q; ++j) {
            support[std::size_t(i)].push_back(j);
        }
    }
    // the least-squares fit of every row on its support
    std::vector<Tensor> rows;
    rows.reserve(std::size_t(r));
    for (int64_t i = 0; i < r; ++i) {
        rows.push_back(aux_refit(phi, target, unit, support[std::size_t(i)], i));
    }
    // the coefficients below the threshold leave the support; the rest are fit again
    for (int it = 0; it < iterations; ++it) {
        bool changed = false;
        for (int64_t i = 0; i < r; ++i) {
            const std::vector<double> c = rows[std::size_t(i)].data();
            std::vector<int64_t> keep;
            for (int64_t j : support[std::size_t(i)]) {
                if (std::abs(c[std::size_t(j)]) >= threshold) {
                    keep.push_back(j);
                }
            }
            if (keep.size() == support[std::size_t(i)].size()) {
                continue;
            }
            support[std::size_t(i)] = keep;
            rows[std::size_t(i)] = aux_refit(phi, target, unit, keep, i);
            changed = true;
        }
        if (!changed) {
            break;
        }
    }
    return support;
}

/// The candidates of every row (ranks, ., q) on its support, and the largest number of ranks.
struct RowCandidates {
    std::vector<Tensor> per_row;
    int64_t ranks = 1;
};

/// The decomposition of every rank on the support of each row.
RowCandidates aux_row_candidates(const Tensor &phi, const Tensor &target, const Tensor &unit,
                                 const std::vector<std::vector<int64_t>> &support) {
    const int64_t q = phi.shape()[1], r = target.shape()[1];
    RowCandidates out;
    for (int64_t i = 0; i < r; ++i) {
        const std::vector<int64_t> &cols = support[std::size_t(i)];
        if (cols.empty()) {
            out.per_row.push_back(phi.zeros_like(Shape{1, 1, q}));
            continue;
        }
        const Tensor c = priv_dmd_candidates_of(phi.take(cols, 1), target.slice(1, i, i + 1));
        out.per_row.push_back(c.matmul(unit.take(cols, 0)));
        out.ranks = std::max(out.ranks, c.shape()[0]);
    }
    return out;
}

/// Rank k of every row, the highest rank of a row where it has fewer.
std::vector<Tensor> aux_rank_blocks(const RowCandidates &rc) {
    std::vector<Tensor> blocks;
    for (const Tensor &c : rc.per_row) {
        std::vector<int64_t> idx;
        idx.reserve(std::size_t(rc.ranks));
        for (int64_t k = 0; k < rc.ranks; ++k) {
            idx.push_back(std::min(k, c.shape()[0] - 1));
        }
        blocks.push_back(c.take(idx, 0));
    }
    return blocks;
}

/// The variables of the nested templates: the data 0 .. d-1, the coefficients a1 then a2.
struct NestedSymbols {
    std::vector<Expr> data, a1, a2;
};

NestedSymbols aux_nested_symbols(int64_t d) {
    NestedSymbols out;
    for (int64_t c = 0; c < d; ++c) {
        out.data.push_back(Expr::var(int(c)));
    }
    for (int64_t c = 0; c < d; ++c) {
        out.a1.push_back(Expr::var(int(d + c)));
    }
    for (int64_t c = 0; c < d; ++c) {
        out.a2.push_back(Expr::var(int(2 * d + c)));
    }
    return out;
}

/// The fit of one nested template: the cost and the coefficients (2 d).
struct TemplateFit {
    double cost = std::numeric_limits<double>::infinity();
    std::vector<double> coef;
};

/// The fit of the template t to the target y over the columns of the data: Levenberg-Marquardt
/// on the residuals at the points (a point where a value is not finite is left out); the cost is
/// infinite where the fit is not finite or the template is not finite at a data point.
TemplateFit aux_fit_template(int t, const Expr &z1, const Expr &z2,
                             const std::vector<Tensor> &columns, const Tensor &v, const Tensor &y,
                             int64_t N, int64_t d, int max_iterations) {
    // the template and its derivatives by the coefficients it reads (a1 alone for t < 4)
    const int64_t P = t < 4 ? d : 2 * d;
    std::vector<Expr> exprs{aux_nested(t, z1, z2)};
    for (int64_t c = 0; c < P; ++c) {
        exprs.push_back(exprs[0].diff(int(d + c)));
    }
    // the residuals at the points; a point where a value is not finite is left out
    const auto evaluate = [&](const Tensor &a, Tensor *jacobian) {
        std::vector<Tensor> vars = columns;
        const Tensor flat = a.reshape(Shape{P});
        for (int64_t c = 0; c < 2 * d; ++c) {
            vars.push_back(c < P ? flat.slice(0, c, c + 1).broadcast_to(Shape{N})
                                 : columns[0].zeros_like());
        }
        const Tensor values = aux_stack(exprs, vars); // (N, 1 + P)
        const Tensor finite = values.isfinite().all(1, true);
        const Tensor safe = Tensor::where(finite, values, values.zeros_like());
        if (jacobian) {
            *jacobian = safe.slice(1, 1, 1 + P).negative();
        }
        return safe.slice(1, 0, 1).squeeze(1).negative() +
               Tensor::where(finite.squeeze(1), y, y.zeros_like());
    };
    const Tensor a = priv_levenberg_marquardt(v.ones_like(Shape{P}), max_iterations, evaluate);
    // the cost at the fit; a fit that leaves out a point (or is not finite) is not taken
    Tensor unused;
    double cost = evaluate(a, &unused).square().sum().item();
    // the template must be finite at every data point
    std::vector<Tensor> vars = columns;
    const std::vector<double> coef = a.data();
    bool finite = true;
    for (const double c : coef) {
        finite = finite && std::isfinite(c);
    }
    if (finite) {
        for (int64_t c = 0; c < 2 * d; ++c) {
            vars.push_back(columns[0].full_like(Shape{N}, c < P ? coef[std::size_t(c)] : 0));
        }
        finite = Expr::eval_tensor({exprs[0]}, vars)[0].isfinite().all(0).item() != 0;
    }
    if (!finite || !std::isfinite(cost)) {
        cost = std::numeric_limits<double>::infinity();
    }
    return {cost, coef};
}

/// The coefficients (2 d) and the number of the nested template of the least cost for the target
/// y, the first one of the least cost kept.
std::vector<double> aux_best_template(const NestedSymbols &sym, const std::vector<Tensor> &columns,
                                      const Tensor &v, const Tensor &y, int64_t N, int64_t d,
                                      int max_iterations) {
    const Expr z1 = aux_linear_form(sym.a1, sym.data), z2 = aux_linear_form(sym.a2, sym.data);
    double best = std::numeric_limits<double>::infinity();
    std::vector<double> best_a;
    int best_t = 0;
    for (int t = 0; t < kNestedTemplates; ++t) {
        TemplateFit fit = aux_fit_template(t, z1, z2, columns, v, y, N, d, max_iterations);
        // the first template of the least cost is kept
        if (fit.cost < best) {
            best = fit.cost;
            best_a = std::move(fit.coef);
            best_a.resize(std::size_t(2 * d), 0.0);
            best_t = t;
        }
    }
    if (best_a.empty()) {
        CORA_FAIL(Error::wrong_value, "identify: no nested template fits the data");
    }
    best_a.push_back(double(best_t));
    return best_a;
}

/// The dynamics of the chosen nested templates: v = [x; u; 1] with the coefficients of the chosen
/// template of every state.
InputVectorField aux_nested_dynamics(const std::vector<std::vector<double>> &chosen, int64_t d) {
    return [chosen, d](const std::vector<Expr> &x, const std::vector<Expr> &u) {
        std::vector<Expr> vars = x;
        vars.insert(vars.end(), u.begin(), u.end());
        vars.emplace_back(1.0);
        std::vector<Expr> f;
        for (const std::vector<double> &a : chosen) {
            std::vector<Expr> c1, c2;
            for (int64_t c = 0; c < d; ++c) {
                c1.emplace_back(a[std::size_t(c)]);
            }
            for (int64_t c = 0; c < d; ++c) {
                c2.emplace_back(a[std::size_t(d + c)]);
            }
            f.push_back(
                aux_nested(int(a.back()), aux_linear_form(c1, vars), aux_linear_form(c2, vars)));
        }
        return f;
    };
}

/// The nested templates from v = [x, u, 1] against the target.
InputVectorField aux_identify_nested_data(const alg::Nested &nested, const Tensor &x,
                                          const Tensor &u, const Tensor &target, bool inputs) {
    std::vector<Tensor> parts{x};
    if (inputs) {
        parts.push_back(u);
    }
    parts.push_back(x.ones_like(Shape{x.shape()[0], 1}));
    const std::vector<Tensor> rows = priv_finite_rows({Tensor::concat(parts, 1), target});
    return priv_identify_nested(rows[0], rows[1], nested.max_iterations);
}

/// The candidates of the decomposition or of sparse regression.
Tensor aux_candidates(const alg::NonlinearIdentify &alg, const Tensor &Z, const Tensor &target) {
    const auto *sparse = std::get_if<alg::Sparse>(&alg);
    return sparse ? priv_sparse_candidates(Z, target, sparse->threshold, sparse->iterations)
                  : priv_dmd_candidates_of(Z, target);
}

/// The fit by simulation of the best candidate, if the algorithm asks for it.
Tensor aux_refine(const alg::NonlinearIdentify &alg, const Tensor &theta, const PrivRun &run,
                  const PrivData &data) {
    if (const auto *fit = std::get_if<alg::SimulationFit>(&alg)) {
        return priv_run_fit(theta, run, data, fit->max_iterations);
    }
    return theta;
}

/// The template of the least cost for every state: the coefficients (2 d) and its number.
std::vector<std::vector<double>> aux_chosen_templates(const NestedSymbols &sym,
                                                      const std::vector<Tensor> &columns,
                                                      const Tensor &v, const Tensor &target,
                                                      int64_t N, int64_t d, int max_iterations) {
    std::vector<std::vector<double>> chosen;
    chosen.reserve(std::size_t(target.shape()[1]));
    for (int64_t i = 0; i < target.shape()[1]; ++i) {
        chosen.push_back(aux_best_template(sym, columns, v, target.slice(1, i, i + 1).squeeze(1), N,
                                           d, max_iterations));
    }
    return chosen;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The Templates ---------------------------------------------------------------------------------

Templates::Templates(InputVectorField generator, int64_t n, int64_t m)
    : generator_(std::move(generator)), n_(n), m_(m) {
    // 1. phi on the symbolic states and inputs
    const auto [x, u] = aux_symbols(n, m);
    phi_ = generator_(x, u);
    // 2. the templates are not empty
    if (phi_.empty()) {
        CORA_FAIL(Error::wrong_value, "identify: the templates phi are empty");
    }
    // 3. and their derivatives by the states
    jacobian_ = aux_state_derivatives(phi_, n);
}

// the values and the derivatives at batches of points
Tensor Templates::operator()(const Tensor &x, const std::optional<Tensor> &u) const {
    // 1. the templates at the rows
    return aux_stack(phi_, aux_variables(x, m_ > 0 ? u : std::nullopt));
}

Tensor Templates::jacobian(const Tensor &x, const std::optional<Tensor> &u) const {
    // 1. the derivatives at the rows, one axis for all of them
    const Tensor J = aux_stack(jacobian_, aux_variables(x, m_ > 0 ? u : std::nullopt));
    // 2. the shape (..., q, n)
    std::vector<int64_t> shape(J.shape().begin(), J.shape().end() - 1);
    shape.insert(shape.end(), {size(), n_});
    // 3. the derivatives
    return J.reshape(Shape(shape));
}

InputVectorField Templates::dynamics(const Tensor &theta) const {
    // 1. the number of rows and of templates, and the coefficients on the host
    const int64_t r = theta.shape()[0], q = size();
    const std::vector<double> values = theta.data();
    // 2. the generator of the templates
    const InputVectorField generator = generator_;
    // 3. the dynamics: the sum of the templates with a coefficient other than zero, per row
    return [generator, values, r, q](const std::vector<Expr> &x, const std::vector<Expr> &u) {
        const std::vector<Expr> phi = generator(x, u);
        std::vector<Expr> f;
        f.reserve(std::size_t(r));
        for (int64_t i = 0; i < r; ++i) {
            f.push_back(aux_row_sum(values, phi, i, q));
        }
        return f;
    };
}

Templates priv_templates(const IdentifyBasis &basis, int64_t n, int64_t m) {
    // 1. the templates of the user
    if (basis.phi) {
        return Templates(*basis.phi, n, m);
    }
    // 2. or those of the kind
    const std::string kind = basis.kind;
    aux_check_kind(kind);
    // 3. the generator of the templates of the kind
    const InputVectorField generator = aux_generator(kind, basis.input_affine);
    // 4. the templates
    return Templates(generator, n, m);
}


// The Data ----------------------------------------------------------------------------------------

PrivData priv_data(const Trajectory &T, bool outputs) {
    // 1. the measured states, or the outputs
    const std::optional<Tensor> &s = outputs && T.y() ? T.y() : T.x();
    // 2. at two or more time points
    if (!s || s->shape()[2] != T.num_steps() || T.num_steps() < 2) {
        CORA_FAIL(Error::wrong_value,
                  "identify: needs the measured states (or outputs) at two or more time points");
    }
    // 3. the first realization of every trajectory
    PrivData d{s->slice(1, 0, 1).squeeze(1), std::nullopt};
    // 4. and the inputs, if there are any
    if (T.u() && T.u()->shape()[2] > 0) {
        d.u = *T.u();
    }
    // 5. the data
    return d;
}

std::vector<Tensor> priv_finite_rows(const std::vector<Tensor> &parts) {
    // 1. a row is kept if every entry of every part is finite
    const std::vector<int64_t> keep = aux_finite_indices(parts);
    // 2. some row is
    if (keep.empty()) {
        CORA_FAIL(Error::wrong_value, "identify: no data point is finite");
    }
    // 3. the kept rows of every part
    std::vector<Tensor> out;
    out.reserve(parts.size());
    // 4. a part without columns stays as it is
    for (const Tensor &p : parts) {
        out.push_back(p.defined() && p.shape().back() > 0 ? p.take(keep, 0) : p);
    }
    // 5. the parts
    return out;
}


// The Errors of the Runs --------------------------------------------------------------------------

std::vector<double> priv_run_errors(const Tensor &thetas, const PrivRun &run,
                                    const PrivData &data) {
    // 1. the measured states, the sizes and the time points of the run
    const Measured m(run, data);
    // 2. the coefficients of all candidates, (R, 1, r, q)
    const int64_t R = thetas.shape()[0];
    const Tensor theta = thetas.expand_dims(1);
    // 3. the squared errors of all candidates, summed over the time points and the trajectories
    const Tensor error =
        run.model == PrivModel::arx ? aux_arx_errors(m, theta, R) : aux_system_errors(m, theta, R);
    // 4. the mean over the time points; a run that diverges is never the best
    return aux_mean_errors(error, m.K);
}

int64_t priv_best(const std::vector<double> &errors) {
    // 1. the first candidate
    int64_t best = 0;
    // 2. a later one replaces it if its error is smaller
    for (std::size_t i = 1; i < errors.size(); ++i) {
        if (errors[i] < errors[std::size_t(best)]) {
            best = int64_t(i);
        }
    }
    // 3. the best candidate
    return best;
}


// The Fit through the Runs -----------------------------------------------------------------------

Tensor priv_run_fit(const Tensor &theta0, const PrivRun &run, const PrivData &data,
                    int max_iterations) {
    // 1. the measured states, and the residuals of all predictions with their Jacobian
    const Measured m(run, data);
    const FitResiduals evaluate(m, theta0.shape()[1]);
    // 2. the fit by Levenberg-Marquardt
    return priv_levenberg_marquardt(theta0, max_iterations, evaluate);
}


// Sparse Regression -------------------------------------------------------------------------------

Tensor priv_sparse_candidates(const Tensor &phi, const Tensor &target, double threshold,
                              int iterations) {
    // 1. the identity, to place the coefficients of the columns
    const Tensor unit = phi.eye_like(phi.shape()[1]);
    // 2. the support of every row by sequentially thresholded least squares
    const auto support = aux_sparse_support(phi, target, unit, threshold, iterations);
    // 3. the decomposition of every rank on the support of each row
    const RowCandidates rc = aux_row_candidates(phi, target, unit, support);
    // 4. rank k of every row, the highest rank of a row where it has fewer
    const std::vector<Tensor> blocks = aux_rank_blocks(rc);
    // 5. the candidates
    return Tensor::concat(blocks, 1);
}


// Nested Templates --------------------------------------------------------------------------------

InputVectorField priv_identify_nested(const Tensor &v, const Tensor &target, int max_iterations) {
    // 1. the number of points and of variables
    const int64_t N = v.shape()[0], d = v.shape()[1];
    // 2. the data as variables 0..d-1, the coefficients a1, a2 as variables d..3d-1
    const NestedSymbols sym = aux_nested_symbols(d);
    // 3. the columns of the data
    std::vector<Tensor> columns;
    columns.reserve(std::size_t(d));
    // 4. one column per variable
    for (int64_t c = 0; c < d; ++c) {
        columns.push_back(v.slice(1, c, c + 1).squeeze(1));
    }
    // 5. the template of the least cost for every state
    const std::vector<std::vector<double>> chosen =
        aux_chosen_templates(sym, columns, v, target, N, d, max_iterations);
    // 6. the dynamics of the chosen templates
    return aux_nested_dynamics(chosen, d);
}


// The Algorithms ----------------------------------------------------------------------------------

InputVectorField priv_identify(const alg::NonlinearIdentify &alg, const IdentifyBasis &basis,
                               const Tensor &x, const Tensor &u, const Tensor &target,
                               PrivModel model, double dt, int64_t order, const PrivData &data) {
    // 1. whether the system has inputs
    const bool inputs = u.defined() && u.shape().back() > 0;
    // 2. nested templates: v = [x, u, 1] against the target
    if (const auto *nested = std::get_if<alg::Nested>(&alg)) {
        return aux_identify_nested_data(*nested, x, u, target, inputs);
    }
    // 3. the templates
    const Templates phi = priv_templates(basis, x.shape()[1], inputs ? u.shape()[1] : 0);
    // 4. the data points that are finite
    const std::vector<Tensor> rows = priv_finite_rows({x, target, inputs ? u : Tensor()});
    // 5. the templates at the data points
    const Tensor Z = phi(rows[0], inputs ? std::optional<Tensor>(rows[2]) : std::nullopt);
    // 6. the candidates of the decomposition or of sparse regression
    const Tensor candidates = aux_candidates(alg, Z, rows[1]);
    // 7. the run of the model
    const PrivRun run{model, phi, dt, order};
    // 8. the candidate of the least error
    const int64_t best = priv_best(priv_run_errors(candidates, run, data));
    // 9. its refinement by the fit, and the dynamics
    return phi.dynamics(aux_refine(alg, candidates.slice(0, best, best + 1).squeeze(0), run, data));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
