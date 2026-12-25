// priv_confirmed - whether the proven reach from a start state shows a violation
//
// The first step end t_k, in the window of a specification (without tolerance), whose set lies
// wholly in violation of it. An unsafe set: every row's upper end over the box of the set is at
// most b; a safe set or invariant: one row's lower end is above b; in exact arithmetic. The steps
// are those of the zonotope reach at tensor order 2 from the point under the constant input u, and
// each needs the plant regular on the box of its set widened by 2^-10. Only a specification with a
// polytope or an interval can be shown violated.
//
// Syntax:
//           std::optional<double> t = priv_confirmed(sys, x0, u, t_final, options, specs);
//
// Inputs:
//           sys - the closed loop
//           start - the start state (n)
//           u - the external input (ne), if the system has any
//           t_final - the horizon
//           options - the options of the reach, as for verify
//           specs - the specifications
//
// Outputs:
//           t - the time of the step end; none if the start shows nothing
//
// See also: priv_falsify, priv_starts, verify.cpp

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA confirms a run by the reach of its start not verifying.
// CORA.cpp: coracpp/neurNetContrSys/falsify

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/neur_net_contr_sys/private/priv_confirmed.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/error_bound.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/neur_net_contr_sys/private/priv_closed_loop.h"
#include "dynamics/neur_net_contr_sys/private/priv_time_grid.h"
#include "dynamics/neur_net_contr_sys/private/priv_verified.h"
#include "global/exact_rational.h"
#include "global/exact_time.h"
#include "global/expr/private/priv_dyn_expr.h"
#include "global/nearest_interval.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The specifications ------------------------------------------------------------------------------

/// A specification as halfspaces: an unsafe set, or one that must hold (safe set, invariant).
struct Forbidden {
    sets::HostH H;
    bool unsafe = false;
    std::optional<std::pair<double, double>> time;
};

/// The covered specifications as halfspaces.
std::vector<Forbidden> aux_forbidden(const TimedSpecifications &specs) {
    std::vector<Forbidden> out;
    for (const TimedSpecification &timed : specs) {
        if (!priv_covered(timed)) {
            continue;
        }
        const ContSet &S = *timed.spec.set();
        const bool unsafe = timed.spec.type() == specification::SpecType::unsafe_set;
        const Polytope P = S.class_id() == ClassId::interval
                               ? Polytope(static_cast<const Interval &>(S))
                               : static_cast<const Polytope &>(S);
        out.push_back({sets::priv_host_h(P.constraints()), unsafe, timed.time});
    }
    return out;
}

/// The lower (upper) end of row i over the box [lo, hi], exact.
ExactRational aux_end(const sets::HostH &H, std::size_t i, const std::vector<double> &lo,
                      const std::vector<double> &hi, bool upper) {
    ExactRational sum;
    for (std::size_t j = 0; j < lo.size(); ++j) {
        const ExactRational a = ExactRational::from_double(H.A[i][j]);
        const ExactRational x = a * ExactRational::from_double(lo[j]);
        const ExactRational y = a * ExactRational::from_double(hi[j]);
        sum = sum + ((x < y) == upper ? y : x);
    }
    return sum;
}

/// Whether every point of the box violates F.
bool aux_box_violates(const Forbidden &F, const std::vector<double> &lo,
                      const std::vector<double> &hi) {
    const std::size_t rows = F.H.b.size();
    if (F.unsafe) {
        bool all = F.H.be.empty();
        for (std::size_t i = 0; i < rows && all; ++i) {
            all = aux_end(F.H, i, lo, hi, true) <= ExactRational::from_double(F.H.b[i]);
        }
        return all;
    }
    for (std::size_t i = 0; i < rows; ++i) {
        if (ExactRational::from_double(F.H.b[i]) < aux_end(F.H, i, lo, hi, false)) {
            return true;
        }
    }
    return false;
}

/// Whether the box of the set violates a specification that is active at t.
bool aux_step_violates(const std::vector<Forbidden> &forbidden, const Zonotope &Z,
                       const ExactTime &t) {
    const Interval I = Z.interval();
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    const auto finite = [](double x) { return std::isfinite(x); };
    if (!std::all_of(lo.begin(), lo.end(), finite) || !std::all_of(hi.begin(), hi.end(), finite)) {
        return false;
    }
    return std::any_of(forbidden.begin(), forbidden.end(), [&](const Forbidden &F) {
        const bool active =
            !F.time || (ExactTime(F.time->first) <= t && t <= ExactTime(F.time->second));
        return active && std::all_of(F.H.b.begin(), F.H.b.end(), finite) &&
               aux_box_violates(F, lo, hi);
    });
}


// The existence of the run ------------------------------------------------------------------------

/// The trees of the flow; none if one of its operations has no tree.
std::optional<std::vector<tensor::DynExpr>> aux_trees(const NonlinearSys &sys) {
    std::vector<tensor::DynExpr> f;
    for (const tensor::Expr &e : sys.expressions()) {
        const std::optional<tensor::DynExpr> tree = tensor::priv_dyn_expr(e);
        if (!tree) {
            return std::nullopt;
        }
        f.push_back(*tree);
    }
    return f;
}

/// Whether every tree is regular on the box of Z widened by 2^-10 and that of U.
bool aux_regular(const std::vector<tensor::DynExpr> &f, const Zonotope &Z,
                 const std::optional<Zonotope> &U) {
    const double delta = std::ldexp(1.0, -10);
    const Interval I = Z.interval();
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    std::vector<Iv> box;
    box.reserve(lo.size() + (U ? std::size_t(U->dim()) : 0));
    for (std::size_t i = 0; i < lo.size(); ++i) {
        box.push_back({lo[i] - delta, hi[i] + delta});
    }
    if (U) {
        const Interval V = U->interval();
        const std::vector<double> l = V.inf().data(), h = V.sup().data();
        for (std::size_t i = 0; i < l.size(); ++i) {
            box.push_back({l[i], h[i]});
        }
    }
    tensor::DynRanges ranges;
    return std::all_of(f.begin(), f.end(), [&](const tensor::DynExpr &e) {
        return tensor::priv_dyn_regular(e, box, ranges);
    });
}


// The reach from the point ------------------------------------------------------------------------

/// The options of the proven steps: zonotopes at tensor order 2 and the error loop.
ClosedLoopOptions aux_proven(const ClosedLoopOptions &options) {
    ClosedLoopOptions out = options;
    out.plant.tensor_order = 2;
    out.plant.error_bound = alg::ErrorBound::loop;
    if (out.plant.linear_step == alg::LinearStep::cora) {
        out.plant.linear_step = alg::LinearStep::closed_form;
    }
    if (out.nn.poly_method != nn::PolyMethod::regression) {
        out.nn.poly_method = nn::PolyMethod::singh;
    }
    out.nn.regression_error = nn::RegressionError::bracket;
    return out;
}

/// What a run of the certificate reads and writes beyond one period.
struct Certificate {
    const NeurNetContrSys &sys;
    const std::vector<tensor::DynExpr> &f;
    const std::vector<Forbidden> &forbidden;
    ClosedLoopOptions options;
    std::optional<Zonotope> U;
    ExactTime now;
    bool regular = true;
};

/// The steps of one period from X: the index of the first violating step end, none without one
/// or once a step is not regular; X becomes the set at the period's end.
std::optional<std::size_t> aux_period(Certificate &c, Zonotope &X,
                                      const std::vector<double> &steps) {
    const Zonotope R0 = c.sys.network().evaluate_with_input(X, c.options.nn);
    alg::Linearization alg = c.options.plant;
    std::optional<NonlinearStep> step;
    for (std::size_t i = 0; i < steps.size(); ++i) {
        alg.time_step = steps[i];
        step = i == 0 ? ZonotopeLoop::first(c.sys.closed_loop(), R0, c.U, alg)
                      : c.sys.closed_loop().post(*step, c.U, alg);
        c.regular = aux_regular(c.f, step->time_interval, c.U);
        if (!c.regular) {
            return std::nullopt;
        }
        c.now = c.now + ExactTime(steps[i]);
        X = ZonotopeLoop::project(step->time_point, c.sys.dim());
        if (aux_step_violates(c.forbidden, X, c.now)) {
            return i;
        }
    }
    return std::nullopt;
}

/// The time of the first violating step end from X over the periods up to t_final.
std::optional<double> aux_first_violation(Certificate &c, Zonotope X, double t_final) {
    const double dt = c.sys.dt();
    const PeriodSteps grid = priv_period_steps(dt, t_final, c.options.plant.time_step);
    const std::int64_t periods = grid.whole + (grid.rest.empty() ? 0 : 1);
    for (std::int64_t p = 0; p < periods && c.regular; ++p) {
        const std::vector<double> &steps = p < grid.whole ? grid.step : grid.rest;
        if (const std::optional<std::size_t> i = aux_period(c, X, steps)) {
            // the time as the reach reports it
            double offset = 0;
            for (std::size_t j = 0; j <= *i; ++j) {
                offset += steps[j];
            }
            const double end = p + 1 < periods ? double(p + 1) * dt : t_final;
            return *i + 1 < steps.size() ? double(p) * dt + offset : end;
        }
    }
    return std::nullopt;
}

/// The first violating step end from `start`; none if the reach explodes or leaves a domain.
std::optional<double> aux_reached(Certificate &c, const Tensor &start, double t_final) {
    try {
        return aux_first_violation(c, Zonotope(start, start.zeros_like({0, start.shape()[0]})),
                                   t_final);
    } catch (const Error &e) {
        if (e.id() != Error::reach_set_explosion && e.id() != Error::out_of_domain) {
            std::rethrow_exception(std::current_exception());
        }
        return std::nullopt;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_covered(const TimedSpecification &spec) {
    // 1. a specification of a set
    const specification::SpecType type = spec.spec.type();
    // 2. custom and logic have none that a box can be held against
    if (type == specification::SpecType::custom || type == specification::SpecType::logic) {
        return false;
    }
    // 3. whose set is an interval, or a polytope with halfspaces
    const ContSet &S = *spec.spec.set();
    return S.class_id() == ClassId::interval ||
           (S.class_id() == ClassId::polytope && static_cast<const Polytope &>(S).is_h_rep());
}

std::optional<double> priv_confirmed(const NeurNetContrSys &sys, const Tensor &start,
                                     const std::optional<Tensor> &u, double t_final,
                                     const ClosedLoopOptions &options,
                                     const TimedSpecifications &specs) {
    // 1. the sets of specifications as halfspaces, and the trees of the extended system
    const std::vector<Forbidden> forbidden = aux_forbidden(specs);
    const std::optional<std::vector<tensor::DynExpr>> f = aux_trees(sys.closed_loop());
    // 2. the input as a set of one point
    const std::optional<Zonotope> U =
        u ? std::optional<Zonotope>(Zonotope(*u, u->zeros_like({0, u->shape()[0]}))) : std::nullopt;
    // 3. the reach from the point, step by step
    std::optional<double> at;
    // 4. only a specification with a set and a plant with trees can be shown violated
    if (!forbidden.empty() && f) {
        Certificate c{sys, *f, forbidden, aux_proven(options), U, {}, true};
        at = aux_reached(c, start, t_final);
    }
    // 5. the record of the tests: whether the start's reach stayed unshown
    priv_record_verdict(!at);
    return at;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
