// priv_identify - the identification of models linear in their coefficients, x+ = Theta phi(x, u)
//
// Not for callers of the classes: the identify of NonlinearSysDT, NonlinearSys, LinearARX and
// NonlinearARX use them. A model is the template functions phi and how it runs (PrivRun): a
// discrete-time step, a step of the classical Runge-Kutta method of x' = Theta phi(x, u), or an
// ARX model whose states are the p past outputs and whose inputs are the p + 1 latest inputs. The
// candidates come from the dynamic mode decomposition (CORA's aux_dynamicModeDecomposition) or
// from sparse regression; priv_run_errors ranks them by simulation (CORA's computeError),
// priv_run_fit refines one by Levenberg-Marquardt through the simulation (CORA's "opt").
//
// Syntax:
//           Templates phi = priv_templates(basis, n, m);
//           Tensor e = priv_run_errors(candidates, run, data);
//
// See also: nonlinear_sys_dt.h, cont_dynamics/linear_sys_dt/private/priv.h

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the declarations of the private functions of identify.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/nonlinear_identify.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {

/// The template functions phi(x, u) of n states and m inputs, evaluated on batches of points.
class Templates {
  public:
    Templates(InputVectorField generator, int64_t n, int64_t m);

    int64_t size() const { return int64_t(phi_.size()); } ///< q
    int64_t states() const { return n_; }                 ///< n
    int64_t inputs() const { return m_; }                 ///< m

    /// phi at the rows x (..., n) and u (..., m): (..., q).
    Tensor operator()(const Tensor &x, const std::optional<Tensor> &u) const;

    /// The derivatives of phi by the states at the rows: (..., q, n).
    Tensor jacobian(const Tensor &x, const std::optional<Tensor> &u) const;

    /// The dynamics Theta phi(x, u) of the coefficients Theta (r, q), as expressions.
    InputVectorField dynamics(const Tensor &theta) const;

  private:
    InputVectorField generator_;
    std::vector<tensor::Expr> phi_, jacobian_; ///< jacobian_ row-major over (i, j)
    int64_t n_, m_;
};

/// The templates of basis for n states and m inputs (CORA's aux_nonlinearBasisFunctions).
Templates priv_templates(const IdentifyBasis &basis, int64_t n, int64_t m);

/// How a model x+ = Theta phi runs: one step, a Runge-Kutta step of dt, or as an ARX model of
/// order p (the states of phi the outputs y(k-p..k-1), its inputs u(k-p..k), oldest first).
enum class PrivModel { discrete, continuous, arx };
struct PrivRun {
    PrivModel model;
    Templates phi;
    double dt = 0;
    int64_t order = 0;
};

/// The measured sequences of trajectories: x (M, K, n) (the outputs of an ARX model) and the
/// inputs u (M, K_u, m) or none; NaN where nothing is measured.
struct PrivData {
    Tensor x;
    std::optional<Tensor> u = std::nullopt;
};

/// The data of the first realization of every trajectory: states, or outputs if outputs.
PrivData priv_data(const Trajectory &T, bool outputs);

/// The rows of the data points (N, .) that are finite in every part.
std::vector<Tensor> priv_finite_rows(const std::vector<Tensor> &parts);

/// The mean squared error of the runs of every candidate Theta (R, r, q) from the first states,
/// summed over the trajectories (CORA's computeError); not finite counts as infinite: (R) on host.
std::vector<double> priv_run_errors(const Tensor &thetas, const PrivRun &run, const PrivData &data);

/// The index of the first least error (CORA's strict comparison).
int64_t priv_best(const std::vector<double> &errors);

/// Theta (r, q) of the least squared error of the runs, by Levenberg-Marquardt from theta0.
Tensor priv_run_fit(const Tensor &theta0, const PrivRun &run, const PrivData &data,
                    int max_iterations);

/// The candidates (R, r, q) of sparse regression: the support by sequentially thresholded least
/// squares of target (N, r) over phi (N, q), then the dynamic mode decomposition of every rank on
/// the support of each row (CORA's aux_refineDynamicModeDecomposition).
Tensor priv_sparse_candidates(const Tensor &phi, const Tensor &target, double threshold,
                              int iterations);

/// CORA's priv_identifyNested: per column of target (N, r) the best of the 36 templates over
/// v = [x, u, 1] (N, n + m + 1); the dynamics f(x, u) of r components.
InputVectorField priv_identify_nested(const Tensor &v, const Tensor &target, int max_iterations);

/// The dynamics fit by alg to the data points x (N, n), u (N, m) (undefined: no inputs) and target
/// (N, r): "nested" over [x, u, 1]; else Theta phi(x, u) of the templates of basis, the candidates
/// ranked and refined by runs of `model` (dt, order) on data.
InputVectorField priv_identify(const alg::NonlinearIdentify &alg, const IdentifyBasis &basis,
                               const Tensor &x, const Tensor &u, const Tensor &target,
                               PrivModel model, double dt, int64_t order, const PrivData &data);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
