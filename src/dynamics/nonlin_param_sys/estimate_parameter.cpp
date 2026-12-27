// estimate_parameter - the parameters that fit measured trajectories best
//
//           min_p sum_k |x'_k - f(x_k, u_k, p)|^2  or  min_p sum_k |x_k - xhat_k(p)|^2
//
// The first fit compares the right-hand side with the derivatives of the data, by central
// differences. With multi_step a second one starts from its result and compares the measured states
// with those that Runge-Kutta steps from the first state of each trajectory predict, whose
// derivatives by the parameters are propagated along. Both are least-squares problems, solved by
// Levenberg-Marquardt with exact Jacobians; the result is a local minimum.
//
// Syntax:
//           Tensor p = sys.estimate_parameter(trajectories);
//           Tensor p = sys.estimate_parameter(trajectories, alg);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and q parameters
//           trajectories - the measured states (n) and, for a system with inputs, the inputs (m)
//           alg - multi_step, max_iterations, initial (q); optional, default: ParameterFit{}
//
// Outputs:
//           p - the parameters (q)
//
// See also: simulate, NonlinearSys::identify

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinParamSys/estimateParameter.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_param_sys/algorithms/parameter_fit.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The dynamics ------------------------------------------------------------------------------------

/// f, df/dp and df/dx of a system on batches of points.
class Field {
  public:
    Field(const NonlinearSys &joint, int64_t q)
        : n_(joint.dim()), m_(joint.input_dim() - q), q_(q), f_(joint.expressions()) {
        for (const Expr &f : f_) {
            for (int64_t k = 0; k < q_; ++k) {
                dp_.push_back(f.diff(int(n_ + m_ + k)));
            }
            for (int64_t j = 0; j < n_; ++j) {
                dx_.push_back(f.diff(int(j)));
            }
        }
    }

    int64_t states() const { return n_; }
    int64_t parameters() const { return q_; }

    /// f (N, n) at the rows x (N, n), u (N, m) and the parameters p (q).
    Tensor value(const Tensor &x, const Tensor &u, const Tensor &p) const {
        return stack(f_, x, u, p);
    }

    /// df/dp (N, n, q).
    Tensor by_parameters(const Tensor &x, const Tensor &u, const Tensor &p) const {
        return stack(dp_, x, u, p).reshape({x.size(0), n_, q_});
    }

    /// df/dx (N, n, n).
    Tensor by_states(const Tensor &x, const Tensor &u, const Tensor &p) const {
        return stack(dx_, x, u, p).reshape({x.size(0), n_, n_});
    }

  private:
    /// The values of the expressions as columns (N, count).
    Tensor stack(const std::vector<Expr> &exprs, const Tensor &x, const Tensor &u,
                 const Tensor &p) const {
        const int64_t N = x.size(0);
        std::vector<Tensor> vars, out;
        for (int64_t i = 0; i < n_; ++i) {
            vars.push_back(x.slice(1, i, i + 1).squeeze(1));
        }
        for (int64_t i = 0; i < m_; ++i) {
            vars.push_back(u.slice(1, i, i + 1).squeeze(1));
        }
        for (int64_t i = 0; i < q_; ++i) {
            vars.push_back(p.slice(0, i, i + 1).broadcast_to({N}));
        }
        for (const Tensor &v : Expr::eval_tensor(exprs, vars)) {
            out.push_back(v.expand_dims(1));
        }
        return Tensor::concat(out, 1);
    }

    int64_t n_, m_, q_;
    std::vector<Expr> f_, dp_, dx_;
};

/// The residuals f(x, u, p) - x' of all data points (N n) and their Jacobian (N n, q).
Tensor aux_derivative_residuals(const Field &field, const DataPoints &data, const Tensor &p,
                                Tensor *J) {
    const int64_t count = data.x.numel();
    if (J) {
        *J = field.by_parameters(data.x, data.u, p).reshape({count, field.parameters()});
    }
    return (field.value(data.x, data.u, p) - data.dx).reshape({count});
}


// The predictions ---------------------------------------------------------------------------------

/// A predicted state (N, n) with its derivatives by the parameters (N, n, q).
struct Prediction {
    Tensor x, S;
};

/// The slope of a prediction: f, and df/dp + df/dx S.
Prediction aux_slope(const Field &field, const Prediction &at, const Tensor &u, const Tensor &p) {
    return {field.value(at.x, u, p),
            field.by_parameters(at.x, u, p) + field.by_states(at.x, u, p).matmul(at.S)};
}

/// The prediction `at` moved by h along the slope k.
Prediction aux_moved(const Prediction &at, const Prediction &k, double h) {
    return {at.x + k.x * h, at.S + k.S * h};
}

/// One classical Runge-Kutta step of size h.
Prediction aux_runge_kutta(const Field &field, const Prediction &at, const Tensor &u,
                           const Tensor &p, double h) {
    const Prediction k1 = aux_slope(field, at, u, p);
    const Prediction k2 = aux_slope(field, aux_moved(at, k1, h / 2), u, p);
    const Prediction k3 = aux_slope(field, aux_moved(at, k2, h / 2), u, p);
    const Prediction k4 = aux_slope(field, aux_moved(at, k3, h), u, p);
    return {at.x + (k1.x + k2.x * 2.0 + k3.x * 2.0 + k4.x) * (h / 6),
            at.S + (k1.S + k2.S * 2.0 + k3.S * 2.0 + k4.S) * (h / 6)};
}

/// The residuals of the predicted states at all time points after the first, and their Jacobian.
Tensor aux_prediction_residuals(const Field &field, const Trajectory &data, const Tensor &p,
                                Tensor *J) {
    const std::vector<double> &t = data.t();
    const Tensor x0 = data.points_at(0);
    const int64_t N = x0.size(0), n = field.states(), q = field.parameters();
    Prediction at{x0, x0.zeros_like({N, n, q})};
    std::vector<Tensor> residuals, jacobians;
    for (std::size_t k = 1; k < t.size(); ++k) {
        // the input of the step is that of its start
        const auto row = int64_t(k) - 1;
        const Tensor u =
            data.u() ? data.u()->slice(1, row, row + 1).squeeze(1) : x0.zeros_like({N, 0});
        at = aux_runge_kutta(field, at, u, p, t[k] - t[k - 1]);
        residuals.push_back((at.x - data.points_at(int64_t(k))).reshape({N * n}));
        jacobians.push_back(at.S.reshape({N * n, q}));
    }
    if (J) {
        *J = Tensor::concat(jacobians, 0);
    }
    return Tensor::concat(residuals, 0);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinParamSys::estimate_parameter are wrong.
void aux_check_inputs(const NonlinParamSys &self, const Trajectory &data,
                      const alg::ParameterFit &alg) {
    validate_options(alg);
    // the states and the inputs of the system
    if (!data.x() || data.x()->size(3) != self.dim() || data.t().size() < 2) {
        CORA_FAIL(Error::dimension_mismatch, "the trajectories need the " +
                                                 std::to_string(self.dim()) +
                                                 " states at two time points or more");
    }
    const int64_t m = data.u() ? data.u()->size(2) : 0;
    if (m != self.input_dim()) {
        CORA_FAIL(Error::dimension_mismatch, "the trajectories have " + std::to_string(m) +
                                                 " inputs, the system " +
                                                 std::to_string(self.input_dim()));
    }
    if (!alg.initial.empty() && int64_t(alg.initial.size()) != self.param_dim()) {
        CORA_FAIL(Error::dimension_mismatch, "initial needs one value per parameter (" +
                                                 std::to_string(self.param_dim()) + ")");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor NonlinParamSys::estimate_parameter(const Trajectory &trajectories,
                                          const alg::ParameterFit &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, trajectories, alg);
    }

    // 1. the field and its derivatives by the parameters and the states
    const Field field(joint_, q_);
    // 2. the start: the given one, else ones
    const Tensor &like = *trajectories.x();
    Tensor p = Tensor::like(
        like, alg.initial.empty() ? std::vector<double>(std::size_t(q_), 1.0) : alg.initial, {q_});
    // 3. the fit of the derivatives of the data
    const DataPoints data = trajectories.data_points(true);
    p = priv_levenberg_marquardt(p, alg.max_iterations, [&](const Tensor &at, Tensor *J) {
        return aux_derivative_residuals(field, data, at, J);
    });
    // 4. the fit of the predicted states
    if (alg.multi_step) {
        p = priv_levenberg_marquardt(p, alg.max_iterations, [&](const Tensor &at, Tensor *J) {
            return aux_prediction_residuals(field, trajectories, at, J);
        });
    }
    // 5. the parameters
    return p;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
