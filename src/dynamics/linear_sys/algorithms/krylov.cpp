// krylov - the steps of the algorithm "krylov" of LinearSys::reach
//
// Every vector of R0 (center c, generators g) and of the first input solution RV gets its own
// subspace (V, H) under A, whose order the error bound of [2] accepts
// (priv_krylov_subspace; the vectors of R0 in restart windows, KrylovWindows); only C V is kept.
// Step k of the homogeneous solution maps each vector v to |v| C V y_k, y_k = e^{H t_k} e_1, and
// adds the curvature |v| C V F(H) y_k (an interval at the start of the step: the standard reach
// of y' = H y; applied at the start of the step, not at its end); the input solution
// adds the box of |v| C V e^{H t} e_1 over the vectors of RV, the constant input its subspace at
// t. With U_0 the input boxes so far and E the box of the subspace errors (the bound of each
// vector times the length of the rows of C): time_point = reduce(H_tp + R_trans + U_0 + E),
// time_interval = reduce(enclose(H_tp,prev, H_tp + R_trans) + U_0 + curvature + E + correction).
// A zero generator of R0 stays a zero column.
//
// Syntax:
//           alg::Steps<> steps = alg.start(sys, problem);
//           std::optional<alg::Step<>> step = steps.next();
//
// Inputs:
//           sys - the system
//           problem - the initial set R0, the input set U (in the input space of B) or none, and
//             t_final
//
// Outputs:
//           step - the output set over the step and at its end; whoever takes the steps decides
//             what is stored
//
// See also: krylov.h, steps.h, priv_krylov_subspace, priv_krylov_inputs, LinearSys::reach
//
// References:
//    [1] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.
//    [2] T. Jawecki, W. Auzinger, O. Koch. "Computable upper error bounds for Krylov
//        approximations to matrix exponentials and associated phi-functions", BIT Numerical
//        Mathematics, 2020.

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   16-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_reach_krylov.m
// CORA: contDynamics/@linearSys/private/priv_initReach_Krylov.m
// CORA: contDynamics/@linearSys/private/priv_subspace_Krylov_jaweckiBound.m
// CORA: contDynamics/@linearSys/private/priv_exponential_Krylov_projected_linSysInput.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/krylov.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/linear_sys/private/priv_krylov.h"

#include "cora/global/error.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The tests' hooks --------------------------------------------------------------------------------

/// The exponential a test set (none: Tensor::expm), and the trace it reads (none: not recorded).
std::function<Tensor(const Tensor &)> g_expm;
KrylovTrace *g_trace = nullptr;


// The subspaces -----------------------------------------------------------------------------------

/// The center and the generators of the zonotope as host vectors; none for a zero vector.
std::vector<std::optional<std::vector<double>>> aux_vectors(const Zonotope &Z) {
    const int64_t n = Z.dim(), m = Z.nr_generators();
    const std::vector<double> c = Z.center().data(), G = Z.generators().data();
    std::vector<std::optional<std::vector<double>>> out;
    // the center (j = -1), then the generators
    for (int64_t j = -1; j < m; ++j) {
        std::vector<double> v(static_cast<size_t>(n));
        double sum = 0.0;
        for (int64_t r = 0; r < n; ++r) {
            v[size_t(r)] = j < 0 ? c[size_t(r)] : G[size_t(j * n + r)];
            sum += v[size_t(r)] * v[size_t(r)];
        }
        if (sum == 0) {
            out.emplace_back();
        } else {
            out.emplace_back(std::move(v));
        }
    }
    return out;
}

/// The vectors of a zonotope in their subspaces, mapped by C: |v| C V and H, or none for v = 0.
struct Projected {
    Tensor proj, H;
};
std::vector<std::optional<Projected>> aux_subspaces(const HostMatVec &A, const Zonotope &Z,
                                                    const Tensor &C, const alg::Krylov &alg,
                                                    double t_final, double &bound) {
    std::vector<std::optional<Projected>> out;
    int64_t order = 15;
    // each nonzero vector in the first subspace that the error bound accepts
    for (const auto &v : aux_vectors(Z)) {
        if (!v) {
            if (g_trace) {
                g_trace->input_spaces.emplace_back();
            }
            out.emplace_back();
            continue;
        }
        const KrylovSubspace S =
            priv_krylov_subspace(A, *v, order, alg.krylov_error, alg.krylov_step, t_final, C);
        priv_krylov_require_ok(S, alg.krylov_error);
        if (g_trace) {
            g_trace->input_spaces.emplace_back(std::in_place, S.V, S.H, S.norm, S.bound);
        }
        bound += S.bound;
        out.emplace_back(Projected{C.matmul(S.V) * S.norm, S.H});
    }
    return out;
}

/// The lengths of the rows of C: the error of a state of 2-norm e is at most e times it per output.
Tensor aux_row_norms(const Tensor &C) {
    // in blocks of rows, so that a large C is not squared as a whole
    std::vector<Tensor> blocks;
    const int64_t p = C.shape()[0];
    for (int64_t first = 0; first < p; first += 64) {
        blocks.push_back(C.slice(0, first, std::min<int64_t>(first + 64, p)).square().sum(1, true));
    }
    return Tensor::concat(blocks, 0).sqrt();
}

/// The set [c G] of the columns `points` with the box of the radius (p, 1) of an error added; the
/// box is left out where the radius is zero.
Zonotope aux_with_error(const Tensor &points, const Tensor &radius) {
    const Tensor c = points.slice(-1, 0, 1), G = points.slice(-1, 1, points.shape().back());
    // the columns as generator rows; the box is diagonal, its own transpose
    const Tensor rows = G.matrix_transpose();
    if (!(radius.max().item() > 0)) {
        return {c.squeeze(-1), rows};
    }
    return {c.squeeze(-1), Tensor::concat({rows, radius.diag()}, -2)};
}


// The homogeneous solution ------------------------------------------------------------------------

/// The vectors of R0 step by step, each in its restart windows (KrylovWindows): y_k = e^{H dt}
/// y_{k-1} and the curvature F(H) y_k of each, from the start of the step, as the standard reach of
/// y' = H y from e_1; the error bound of each vector is that of its window.
class Homogeneous {
  public:
    Homogeneous(const HostMatVec &A, const Zonotope &Z, const Tensor &C, const alg::Krylov &alg,
                double t_final)
        : C_(C), alg_(alg) {
        const int64_t steps = priv_num_steps(t_final, alg.time_step);
        // a window sequence per nonzero vector
        for (auto &v : aux_vectors(Z)) {
            if (!v) {
                vectors_.emplace_back();
                continue;
            }
            vectors_.emplace_back(
                Vector{KrylovWindows(A, std::move(*v), alg.time_step, steps, alg.krylov_error,
                                     alg.krylov_step, 15, Z.center()),
                       {},
                       {},
                       {},
                       std::nullopt,
                       0,
                       0});
        }
        // the windows of each vector, as a test reads them
        if (g_trace) {
            for (const auto &v : vectors_) {
                g_trace->vectors.push_back(
                    v ? std::optional<std::vector<KrylovTrace::Window>>(std::in_place)
                      : std::nullopt);
            }
        }
    }

    /// The next time point [c, G] (p, 1 + m), the curvature over the step and the bound of the
    /// error of the vectors: the point of the start of the step gets F(H) y_k, a generator's
    /// trajectory is scaled by [-1, 1].
    std::tuple<Tensor, Interval, double> next(int64_t p, const Tensor &like) {
        std::vector<Tensor> columns;
        Interval curvature(like.zeros_like({p}), like.zeros_like({p}));
        double error = 0;
        for (size_t j = 0; j < vectors_.size(); ++j) {
            if (!vectors_[j]) { // a zero vector stays zero
                columns.push_back(like.zeros_like({p, 1}));
                continue;
            }
            Vector &s = *vectors_[j];
            if (s.left == 0) {
                aux_restart(s, j);
            }
            // the curvature acts on the state at the start of the step
            const int64_t k = s.y.shape()[0];
            const Zonotope point(s.y.squeeze(-1), s.y.zeros_like({0, k}));
            const Interval small = point.linear_map(*s.F).interval();
            Interval lifted = small.linear_map(s.proj);
            if (j > 0) { // a generator: alpha in [-1, 1] times the interval
                const Tensor radius = lifted.inf().abs().maximum(lifted.sup().abs());
                lifted = Interval(radius.negative(), radius);
            }
            curvature = curvature + lifted;
            s.y = s.e_hdt.matmul(s.y);
            --s.left;
            error += s.error;
            columns.push_back(s.proj.matmul(s.y));
        }
        return {Tensor::concat(columns, -1), curvature, error};
    }

  private:
    /// A vector with its windows and the current one: C V |s|, e^{H dt}, F(H), y, steps left.
    struct Vector {
        KrylovWindows windows;
        Tensor proj, e_hdt, y;
        std::optional<Interval> F;
        double error;
        int64_t left;
    };

    /// The next window of the vector j.
    void aux_restart(Vector &s, size_t j) const {
        const KrylovWindow w = s.windows.next();
        s.proj = C_.matmul(w.V) * w.norm;
        s.e_hdt = priv_krylov_expm(w.H * alg_.time_step);
        s.F = LinearSys(w.H).correction_matrix_state(alg_.time_step, alg_.taylor_terms);
        s.y = w.H.eye_like(w.order).slice(-1, 0, 1);
        s.error = w.error;
        s.left = w.steps;
        if (g_trace) {
            g_trace->vectors[j]->push_back({w.V, w.H, w.norm, *s.F, s.error, s.left});
        }
    }

    Tensor C_;
    alg::Krylov alg_;
    std::vector<std::optional<Vector>> vectors_;
};


// The input solution ------------------------------------------------------------------------------

/// |v| C V e^{H t} e_1 of each vector (zero for none), as columns.
Tensor aux_at_time(const std::vector<std::optional<Projected>> &spaces, double t, int64_t p,
                   const Tensor &like) {
    std::vector<Tensor> columns;
    columns.reserve(spaces.size());
    for (const auto &s : spaces) {
        columns.push_back(s ? s->proj.matmul(priv_krylov_expm(s->H * t).slice(-1, 0, 1))
                            : like.zeros_like({p, 1}));
    }
    return Tensor::concat(columns, -1);
}


/// What the steps start from: the subspaces of the inputs, the windows of R0 and the output map.
struct Setup {
    Tensor like, C, rows;
    int64_t p;
    KrylovConstantInput constant;
    Zonotope RV;
    std::vector<std::optional<Projected>> input_spaces;
    Projected u_space;
    Tensor error_rv, error_trans;
    Homogeneous homogeneous;
};

/// The subspaces and windows of the problem (sys, the initial and the input set), once for all
/// steps.
Setup aux_setup(const LinearSys &sys, const ReachProblem<> &problem, const alg::Krylov &alg) {
    const Zonotope &R0 = *problem.initial_set;
    const double t_final = problem.t_final;
    const int64_t n = sys.dim();
    const Tensor &like = R0.center(); // the backend and the dtype
    const Tensor C = sys.C() ? *sys.C() : like.eye_like(n);
    const HostMatVec A = priv_state_matvec(sys);
    // the input set split into its center u_trans and the rest, both through B
    Zonotope V(like.zeros_like({n}), like.zeros_like({0, n}));
    std::vector<double> u_trans(size_t(n), 0.0);
    if (problem.input_set) {
        const Tensor &B = *sys.B();
        V = Zonotope(problem.input_set->center().zeros_like(), problem.input_set->generators())
                .linear_map(B);
        u_trans = B.matmul(problem.input_set->center().expand_dims(-1)).data();
    }
    // the subspaces of the constant input and the input solution, and the length of the rows of C
    if (g_trace) {
        *g_trace = KrylovTrace{{}, {}, std::nullopt, V, u_trans, std::nullopt};
    }
    Tensor rows = aux_row_norms(C);
    KrylovConstantInput constant = priv_krylov_constant_input(A, u_trans, C, alg, t_final);
    double bound_rv = 0;
    Zonotope RV = priv_krylov_input_solution(A, V, alg, t_final);
    auto input_spaces = aux_subspaces(A, RV, C, alg, t_final, bound_rv);
    Homogeneous homogeneous(A, R0, C, alg, t_final);
    Projected u_space{constant.proj, constant.H};
    Tensor error_rv = rows * bound_rv, error_trans = rows * constant.bound;
    // what the setup took from the other Krylov files, as a test reads it
    if (g_trace) {
        g_trace->RV = RV;
        g_trace->constant = constant;
    }
    return {like,
            C,
            rows,
            C.shape()[0],
            std::move(constant),
            std::move(RV),
            std::move(input_spaces),
            std::move(u_space),
            std::move(error_rv),
            std::move(error_trans),
            std::move(homogeneous)};
}


// The checks --------------------------------------------------------------------------------------

/// Raises if reach is not on a single system and initial set (a batch of systems has no host A).
void aux_check_inputs(const LinearSys &sys, const ReachProblem<> &problem) {
    if (!(problem.initial_set->center().ndim() == 1 && (sys.A_sparse() || sys.A().ndim() == 2))) {
        CORA_FAIL(Error::not_supported,
                  std::string("alg::Krylov takes a single system and initial set"));
    }
}

/// The steps of the algorithm: the setup, the set at the start of the step and the input boxes so
/// far.
class KrylovSteps {
  public:
    KrylovSteps(const LinearSys &sys, const ReachProblem<> &problem, const alg::Krylov &options)
        : options_(options), setup_(aux_setup(sys, problem, options)),
          initial_(problem.initial_set->linear_map(setup_.C)), previous_(initial_),
          steps_(priv_num_steps(problem.t_final, options.time_step)) {}

    /// The output set of the initial set.
    Zonotope initial() const { return initial_; }

    /// The step size.
    double time_step() const { return options_.time_step; }

    /// The next step, none after the last.
    std::optional<alg::Step<>> next() {
        // 1. the horizon is reached: no step
        if (k_ > steps_) {
            return std::nullopt;
        }
        // 2. the time at the end of the step
        const double t = k_++ * options_.time_step;
        // 3. the homogeneous solution with the error of its subspaces
        const auto [Htp, curvature, error_box] = homogeneous_part();
        // 4. the constant input and the input solution of this step
        const auto [R_trans, U0_set] = inputs(t);
        // 5. the sets of the step, the error of the homogeneous part added to both of its ends
        const Zonotope Rhom_tp = Htp + R_trans;
        const Zonotope R_ti =
            previous_.enclose(Rhom_tp) + U0_set + (curvature + error_box).zonotope() +
            priv_krylov_input_curvature(setup_.constant, setup_.C, t - options_.time_step);
        // 6. the end of this step is the start of the next
        previous_ = Rhom_tp;
        // 7. both sets reduced; the one at the end also carries the error
        return alg::Step<>{
            (Rhom_tp + U0_set + error_box.zonotope()).reduce(options_.zonotope_order),
            R_ti.reduce(options_.zonotope_order), options_.time_step};
    }

  private:
    /// The homogeneous solution of the step: the set at its end, the curvature over it, and the
    /// box of the error of the subspaces.
    std::tuple<Zonotope, Interval, Interval> homogeneous_part() {
        const auto [points, curvature, error] = setup_.homogeneous.next(setup_.p, setup_.like);
        const Tensor error_r0 = (setup_.rows * error).squeeze(-1); // the row norms are a column
        // the columns [c G] of the points: the center, then the generators as rows
        const Zonotope Htp(points.slice(-1, 0, 1).squeeze(-1),
                           points.slice(-1, 1, points.shape().back()).matrix_transpose());
        return {Htp, curvature, Interval(error_r0.negative(), error_r0)};
    }

    /// The constant input at time t, and the box of the input solutions up to t.
    std::pair<Zonotope, Zonotope> inputs(double t) {
        const Setup &c = setup_;
        const Zonotope RV_proj =
            U0_ ? aux_with_error(aux_at_time(c.input_spaces, t, c.p, c.like), c.error_rv)
                : c.RV.linear_map(c.C);
        U0_ = U0_ ? *U0_ + RV_proj.interval() : RV_proj.interval();
        return {aux_with_error(aux_at_time({c.u_space}, t, c.p, c.like), c.error_trans),
                U0_->zonotope()};
    }

    alg::Krylov options_;
    Setup setup_;
    Zonotope initial_, previous_;
    std::optional<Interval> U0_;
    int steps_, k_ = 1;
};

} // namespace

namespace alg {


// ===========================================  MAIN  =========================================== //

void Krylov::check(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. a single system and initial set
    aux_check_inputs(sys, problem);
}

Steps<> Krylov::start(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the subspaces of the inputs and the windows of the initial set
    return Steps<>(KrylovSteps(sys, problem, *this));
}

} // namespace alg


// The tests' hooks --------------------------------------------------------------------------------

Tensor priv_krylov_expm(const Tensor &M) {
    // 1. the exponential that was set, else the backend's
    return g_expm ? g_expm(M) : M.expm();
}

void priv_krylov_set_expm(std::function<Tensor(const Tensor &)> expm) {
    // 1. the exponential of every Krylov step from now on
    g_expm = std::move(expm);
}

void priv_trace_krylov(KrylovTrace *trace) {
    // 1. the trace the next runs fill (none: no trace)
    g_trace = trace;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
