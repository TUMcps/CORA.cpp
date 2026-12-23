// krylov - the steps of the algorithm "krylov" of LinearSys::reach
//
// The proven LinearSys.reachKrylovSoundFloat of CORALean, an enclosure at every sound dtype by
// reachKrylovSoundFloat_outer: the center and each generator of R0 and each column of B follow
// their own restart windows on A (KrylovTrack), and the sets of a step are formed from the boxes of
// the vectors' outputs at both ends, their curvature, the windows' errors and the input's
// integrand boxed per step (KrylovSets). Every step runs at nearest; its error terms are 0 there.
// The set before the first step, C R0, is not a step of the proven algorithm. Where the states have
// unbalanced units, the vectors run in the states S^-1 x with the outputs C S (priv_krylov_scale).
//
// Two departures from the Lean algorithm, which returns such sets: a step whose sets have NaN or
// infinite entries (an overflow) is Error::reach_set_explosion, and so is an initial set with such
// entries.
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
// See also: krylov.h, steps.h, priv_krylov_reach.h, LinearSys::reach
//
// References:
//    [1] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.
//    [2] T. Jawecki, W. Auzinger, O. Koch. "Computable upper error bounds for Krylov
//        approximations to matrix exponentials and associated phi-functions", BIT Numerical
//        Mathematics, 2020.

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_reach_krylov.m
// CORA: contDynamics/@linearSys/private/priv_initReach_Krylov.m
// CORA: contDynamics/@linearSys/private/priv_subspace_Krylov_jaweckiBound.m
// CORA: contDynamics/@linearSys/private/priv_exponential_Krylov_projected_linSysInput.m
// CORALean: ContDynamics/LinearSys/Operations/ReachKrylovSoundFloat.lean
// CORALean: ContDynamics/LinearSys/Theorems/IsTrajectoryDiagScaling.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/krylov.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_krylov_reach.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "dynamics/linear_sys/private/priv_krylov_scaling.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The trace a test reads (none: not recorded).
KrylovReachTrace *g_trace = nullptr;


// The vectors -------------------------------------------------------------------------------------

/// The columns of the row-major (r, c) data as host vectors.
std::vector<std::vector<double>> aux_columns(const std::vector<double> &data, int64_t r,
                                             int64_t c) {
    std::vector<std::vector<double>> out(static_cast<size_t>(c),
                                         std::vector<double>(static_cast<size_t>(r)));
    for (int64_t i = 0; i < r; ++i) {
        for (int64_t j = 0; j < c; ++j) {
            out[size_t(j)][size_t(i)] = data[size_t(i * c + j)];
        }
    }
    return out;
}

/// The vectors in the order of LinearSys.reachKrylovSoundFloat: the center of R0, its generators,
/// and the columns of B if there is an input set.
std::vector<std::vector<double>> aux_vectors(const LinearSys &sys, const ReachProblem<> &problem) {
    const Zonotope &R0 = *problem.initial_set;
    const int64_t n = R0.dim(), h = R0.nr_generators();
    std::vector<std::vector<double>> out{R0.center().data()};
    // the generators are the rows of G (h, n)
    const std::vector<double> G = R0.generators().data();
    for (int64_t i = 0; i < h; ++i) {
        out.emplace_back(G.begin() + std::ptrdiff_t(i * n),
                         G.begin() + std::ptrdiff_t((i + 1) * n));
    }
    if (problem.input_set) {
        const Tensor &B = *sys.B();
        for (auto &b : aux_columns(B.data(), n, B.shape()[1])) {
            out.push_back(std::move(b));
        }
    }
    return out;
}

/// rho_U = sum_k |G_U| of each input, summed from the last generator (none: no input).
std::vector<double> aux_input_radius(const ReachProblem<> &problem) {
    if (!problem.input_set) {
        return {};
    }
    const Zonotope &U = *problem.input_set;
    const int64_t m = U.dim(), k = U.nr_generators();
    const std::vector<double> G = U.generators().data(); // (k, m): the generators as rows
    std::vector<double> out(static_cast<size_t>(m));
    for (int64_t l = 0; l < m; ++l) {
        out[size_t(l)] =
            lean_sum(k, [&](int64_t j) { return lean_absolute(G[size_t(j * m + l)]); });
    }
    return out;
}


// The checks --------------------------------------------------------------------------------------

/// Raises if reach is not on a single system and initial set (a batch of systems has no host A).
void aux_check_inputs(const LinearSys &sys, const ReachProblem<> &problem) {
    if (!(problem.initial_set->center().ndim() == 1 && (sys.A_sparse() || sys.A().ndim() == 2))) {
        CORA_FAIL(Error::not_supported,
                  std::string("alg::Krylov takes a single system and initial set"));
    }
}

/// Raises if an entry of Z is NaN or infinite: `name` says which set it is.
void aux_check_finite(const Zonotope &Z, const std::string &name) {
    for (const Tensor &entries : {Z.center(), Z.generators()}) {
        for (const double x : entries.data()) {
            if (!std::isfinite(x)) {
                CORA_FAIL(Error::reach_set_explosion,
                          name + " has NaN or infinite entries: the state or a bound of its error "
                                 "overflows (lower t_final)");
            }
        }
    }
}


// The steps ---------------------------------------------------------------------------------------

/// The steps of the algorithm: the tracks of the vectors, the sets formed from them, the step
/// count.
class KrylovSteps {
  public:
    KrylovSteps(const LinearSys &sys, const ReachProblem<> &problem, const alg::Krylov &options)
        : options_(options), A_(priv_state_matvec(sys)),
          initial_(sys.C() ? problem.initial_set->linear_map(*sys.C()) : *problem.initial_set),
          steps_(priv_num_steps(problem.t_final, options.time_step)),
          h_(problem.initial_set->nr_generators()),
          sets_(sys.C() ? sys.C()->shape()[0] : sys.dim(),
                problem.input_set ? problem.input_set->center().data() : std::vector<double>(),
                aux_input_radius(problem), options.time_step, options.zonotope_order,
                problem.initial_set->center()) {
        // 1. the set before the first step
        aux_check_finite(initial_, "the initial set");
        // 2. the vectors and the output map, in the states S^-1 x where that is a gain
        std::vector<std::vector<double>> vectors = aux_vectors(sys, problem);
        KrylovOutputs C = priv_krylov_outputs(sys.C(), sys.dim());
        scales_ = priv_krylov_scale(A_, vectors, C, options.time_step * double(steps_));
        const auto outputs = std::make_shared<const KrylovOutputs>(std::move(C));
        // 3. a track per vector: the center, the generators, the columns of B
        tracks_.reserve(vectors.size());
        for (auto &v : vectors) {
            tracks_.emplace_back(A_, std::move(v), outputs, options.time_step, steps_,
                                 options.krylov_error, options.krylov_step,
                                 problem.initial_set->center());
        }
    }

    /// The output set of the initial set (C R0: not a step of the proven algorithm).
    Zonotope initial() const { return initial_; }

    /// The step size.
    double time_step() const { return options_.time_step; }

    /// The next step, none after the last.
    std::optional<alg::Step<>> next() {
        // 1. the horizon is reached: no step
        if (k_ >= steps_) {
            return std::nullopt;
        }
        ++k_;
        // 2. the step of every vector: the center, the generators, the columns of B
        const KrylovTrackStep &rc = tracks_[0].next();
        std::vector<const KrylovTrackStep *> rg, rb;
        for (size_t i = 1; i < tracks_.size(); ++i) {
            (int64_t(i) <= h_ ? rg : rb).push_back(&tracks_[i].next());
        }
        // 3. the sets at the end of the step and over it
        auto [time_point, time_interval] = sets_.next(rc, rg, rb);
        // 4. sets with NaN are no enclosure, and a test on them could answer "safe"
        const std::string step = "step " + std::to_string(k_);
        aux_check_finite(time_point, "the set at the end of " + step);
        aux_check_finite(time_interval, "the set over " + step);
        // 5. what the tracks ran, for a test
        record();
        return alg::Step<>{std::move(time_point), std::move(time_interval), options_.time_step};
    }

  private:
    /// The plans of the windows so far and the Lyapunov weight that was tried, into the trace.
    void record() const {
        if (!g_trace) {
            return;
        }
        g_trace->scales = scales_;
        g_trace->plans.clear();
        g_trace->weighted = false;
        for (const KrylovTrack &t : tracks_) {
            g_trace->plans.push_back(t.plan());
            g_trace->weighted = g_trace->weighted || t.weighted();
        }
        if (g_trace->weighted && A_.lyapunov_slot->formed) {
            g_trace->P = A_.lyapunov_slot->P;
            g_trace->L = A_.lyapunov_slot->L;
            g_trace->a = A_.lyapunov_slot->a;
            g_trace->growth = A_.lyapunov_slot->growth;
        }
    }

    alg::Krylov options_;
    HostMatVec A_;
    std::vector<int> scales_; ///< the exponents of S, empty for S = I
    Zonotope initial_;
    int64_t steps_, h_, k_ = 0;
    KrylovSets sets_;
    std::vector<KrylovTrack> tracks_;
};

} // namespace

namespace alg {


// ===========================================  MAIN  =========================================== //

void Krylov::check(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. a single system and initial set
    aux_check_inputs(sys, problem);
}

Steps<> Krylov::start(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the tracks of the vectors and the sets formed from them
    return Steps<>(KrylovSteps(sys, problem, *this));
}

} // namespace alg


// The tests' hooks --------------------------------------------------------------------------------

void priv_trace_krylov(KrylovReachTrace *trace) {
    // 1. the trace the next runs fill (none: no trace)
    g_trace = trace;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
