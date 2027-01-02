// priv_verify_stl_kochdumper - the formula checked on reachable sets with one factor per input step
//
// A pass with step dt computes sets of the states in the factors a = (a_0, a_1, ..): the initial
// state is c + G0 a_0 and the input c_u + G_u a_i over step i. A time point set is
// c_i + Ga_i a + E_i b, b in [-1, 1]: E_i holds the deviation of a time-varying input from its
// average. The set over step i is the chord between the point set before it and its image under
// the constant input, widened by the curvature and by the whole input of the step.
// The formula in sampled time (Roehm et al.) is then read on the sets: for every comparison the
// factors {C a <= d} for which some state of the set violates it. "And" collects these regions,
// "or" intersects them; no region left means that the formula holds. The regions of the negated
// formula are avoided by a mixed-integer program: such factors give a run that violates the
// formula.
//
// Syntax:
//           VerifyResult res = priv_verify_stl_kochdumper(sys, problem, specs, alg);
//
// See also: priv_verify_stl.h
//
// References: none (the CORA file names no paper for the method)

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/private/priv_verifySTL_kochdumper.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/stl_kochdumper.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_verify_stl.h"

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/milinprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/stl.h"
#include "dynamics/linear_sys/private/priv_verify.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;
using namespace cora::specification;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The problem -------------------------------------------------------------------------------------

/// The order of the Taylor series of the curvature.
constexpr int kTaylorTerms = 10;
/// The most regions of a formula, and of the pairs of one "or", before a pass gives up.
constexpr std::size_t kMaxRegions = 20000;
/// The margin by which a falsifying factor vector lies outside every region.
constexpr double kMargin = 1e-8; // NOLINT(tolerance): the margin of a witness
/// What the bound of a region is widened by against rounding, relative.
constexpr double kWiden = 1e-10; // NOLINT(tolerance): outward against rounding

/// x' = A x + u_c + GU a, x(0) = c0 + G0 a_0, y = C x + k.
struct Model {
    Tensor A, u_c, GU, c0, G0, C;
    std::vector<double> k;
    int64_t n = 0, p = 0, m = 0, px = 0; ///< states, outputs, input and initial factors
};

/// A set of states c + Ga a + E b + [-r, r] over the factors a.
struct StateSet {
    Tensor c, Ga, E, r;
};

/// No column, for a set without error generators.
Tensor aux_empty(const Model &s) { return Tensor::like(s.A, {}, {s.n, 0}); }


// The reachable sets ------------------------------------------------------------------------------

/// The sets of the pass with step dt, computed when first read.
class Reach {
  public:
    Reach(const LinearSys &sys, const Model &s, double dt) : s_(s), dt_(dt) {
        const int64_t n = s.n;
        const Tensor zero = s.A.zeros_like({n, 2 * n});
        const Tensor eye = s.A.eye_like(n);
        const auto exp_block = [&](const Tensor &M) {
            const Tensor block = Tensor::concat({Tensor::concat({M, eye}, 1), zero}, 0) * dt;
            return block.expm().slice(0, 0, n);
        };
        // e^{A dt} and its integral, the integral of e^{|A| t}
        const Tensor top = exp_block(s.A);
        Phi_ = top.slice(1, 0, n);
        T_ = top.slice(1, n, 2 * n);
        const Tensor Tabs = exp_block(s.A.abs()).slice(1, n, 2 * n);
        // the curvature of the state and of the constant input
        const Interval F = sys.correction_matrix_state(dt, kTaylorTerms);
        const Interval G = sys.correction_matrix_input(dt, kTaylorTerms);
        Fc_ = (F.inf() + F.sup()) * 0.5;
        Fr_ = (F.sup() - F.inf()) * 0.5;
        input_curv_c_ = ((G.inf() + G.sup()) * 0.5).matmul(s.u_c);
        input_curv_r_ = ((G.sup() - G.inf()) * 0.5).matmul(s.u_c.abs());
        // the input of a step: all of it, and its deviation from its average
        const Tensor width = s.GU.abs().sum(1).reshape({n, 1});
        step_box_ = Tabs.matmul(width);
        deviation_ = (Tabs - eye * dt).abs().matmul(width) * 2.0;
        push({s.c0, s.G0, aux_empty(s), s.A.zeros_like({n, 1})});
    }

    /// The set at the time k dt.
    const StateSet &point(std::size_t k) {
        while (points_.size() <= k) {
            const StateSet &P = points_.back();
            StateSet Q;
            Q.c = Phi_.matmul(P.c) + T_.matmul(s_.u_c);
            Q.Ga = Tensor::concat({Phi_.matmul(P.Ga), T_.matmul(s_.GU)}, 1);
            Q.E = deviation_.abs().sum().item() != 0
                      ? Tensor::concat({Phi_.matmul(P.E), deviation_.diag()}, 1)
                      : P.E;
            Q.r = P.r;
            push(std::move(Q));
        }
        return points_[k];
    }

    /// The set over the times [k dt, (k + 1) dt].
    const StateSet &interval(std::size_t k) {
        const auto found = intervals_.find(k);
        if (found != intervals_.end()) {
            return found->second;
        }
        const StateSet P = point(k);
        const Tensor cq = Phi_.matmul(P.c) + T_.matmul(s_.u_c);
        const Tensor Gq = Phi_.matmul(P.Ga), Eq = Phi_.matmul(P.E);
        StateSet I;
        I.Ga = (P.Ga + Gq) * 0.5;
        I.c = (P.c + cq) * 0.5 + Fc_.matmul(P.c) + input_curv_c_;
        // the chord: its direction and the products of it with the factors
        I.E = Tensor::concat(
            {(P.c - cq) * 0.5, (P.Ga - Gq) * 0.5, (P.E + Eq) * 0.5, (P.E - Eq) * 0.5}, 1);
        const Tensor radius =
            P.Ga.abs().sum(1).reshape({s_.n, 1}) + P.E.abs().sum(1).reshape({s_.n, 1});
        I.r = Fc_.abs().matmul(radius) + Fr_.matmul(P.c.abs() + radius) + input_curv_r_ + step_box_;
        return intervals_.emplace(k, std::move(I)).first->second;
    }

    /// The step size.
    double dt() const { return dt_; }

  private:
    void push(StateSet S) { points_.push_back(std::move(S)); }

    const Model &s_;
    double dt_;
    Tensor Phi_, T_, Fc_, Fr_, input_curv_c_, input_curv_r_, step_box_, deviation_;
    std::vector<StateSet> points_;
    std::map<std::size_t, StateSet> intervals_;
};


// The regions of the factors ----------------------------------------------------------------------

/// The factors a with C a <= d (the factors past C are free).
struct Row {
    std::vector<double> C;
    double d = 0;
};

/// A region: the rows that all hold, as sorted indices (none: every factor vector).
using Region = std::vector<int>;
/// The union of regions.
using Regions = std::vector<Region>;

double aux_abs_sum(const std::vector<double> &v) {
    double s = 0;
    for (const double x : v) {
        s += std::abs(x);
    }
    return s;
}

/// The formulas of sampled time read on the sets of one pass.
class Checker {
  public:
    Checker(const Model &s, Reach &reach, std::size_t max_steps)
        : s_(s), reach_(reach), max_steps_(max_steps) {}

    /// The factors for which the formula may be violated at the time `t` in steps.
    Regions violations(const Stl &phi, double t) {
        const StlKind kind = phi.kind();
        if (kind == StlKind::true_) {
            return {};
        }
        if (kind == StlKind::false_) {
            return {Region{}};
        }
        if (kind == StlKind::and_) {
            Regions out = violations(phi.lhs(), t);
            const Regions right = violations(phi.rhs(), t);
            out.insert(out.end(), right.begin(), right.end());
            return aux_minimal(std::move(out));
        }
        if (kind == StlKind::or_) {
            const Regions left = violations(phi.lhs(), t);
            return left.empty() ? left : aux_meet(left, violations(phi.rhs(), t));
        }
        if (kind == StlKind::next) {
            return violations(phi.lhs(), t + phi.from());
        }
        // a window of one step: every state of the set over the step
        if ((kind == StlKind::globally || kind == StlKind::finally) && !phi.lhs().temporal()) {
            return violations(phi.lhs(), t + 0.5);
        }
        if (kind == StlKind::comparison) {
            return comparison(phi, t);
        }
        CORA_FAIL(Error::not_supported,
                  "stl_kochdumper takes comparisons joined by the logic and the temporal "
                  "operators, not " +
                      phi.to_string());
    }

    /// Whether the pass became too large to finish: its regions then decide nothing.
    bool gave_up() const { return gave_up_; }

    /// The rows that the regions name.
    const std::vector<Row> &rows() const { return rows_; }

  private:
    /// The comparison on the set at the time point t or over the step of t.
    Regions comparison(const Stl &phi, double t) {
        const std::string key = phi.to_string() + "@" + std::to_string(t);
        const auto found = cache_.find(key);
        if (found != cache_.end()) {
            return found->second;
        }
        const auto k = std::size_t(std::floor(t));
        const bool over_step = t - std::floor(t) > 0.25;
        if (k + (over_step ? 1 : 0) > max_steps_) {
            return give_up();
        }
        const StateSet &S = over_step ? reach_.interval(k) : reach_.point(k);
        // the halfspace a' y <= b that the comparison holds on
        if (!phi.is_linear_predicate()) {
            CORA_FAIL(Error::not_supported,
                      "stl_kochdumper takes linear comparisons, not " + phi.to_string());
        }
        const Polytope::Constraints H = phi.convert2set().as<Polytope>().constraints();
        const std::vector<double> a = H.A.data(), b = H.b.data();
        const auto nv = std::size_t(H.A.shape()[1]);
        if (nv > std::size_t(s_.p)) {
            CORA_FAIL(Error::wrong_value,
                      "the formula " + phi.to_string() + " reads more outputs than the system has");
        }
        std::vector<double> full(std::size_t(s_.p), 0.0);
        std::copy(a.begin(), a.begin() + std::ptrdiff_t(nv), full.begin());
        double bound = b.at(0);
        for (std::size_t i = 0; i < full.size(); ++i) {
            bound -= full[i] * s_.k[i];
        }
        // violated where -a' C x <= -(b - a' k)
        const Tensor m = -Tensor::like(s_.A, full, {1, s_.p}).matmul(s_.C);
        // the rows of the violating factors, widened by the errors of the set
        Row row;
        row.C = m.matmul(S.Ga).data();
        const double value = m.matmul(S.c).data().at(0);
        const double spread = (S.E.shape()[1] > 0 ? m.matmul(S.E).abs().sum().item() : 0.0) +
                              m.abs().matmul(S.r).data().at(0);
        row.d = -bound - value + spread;
        row.d += kWiden * (1 + std::abs(row.d));
        Regions out;
        if (-aux_abs_sum(row.C) <= row.d) {
            // every factor vector of the box, or a part of it
            if (aux_abs_sum(row.C) <= row.d) {
                out = {Region{}};
            } else {
                rows_.push_back(std::move(row));
                out = {Region{int(rows_.size()) - 1}};
            }
        }
        return cache_.emplace(key, std::move(out)).first->second;
    }

    /// Every factor vector may violate, which claims nothing; the pass is over.
    Regions give_up() {
        gave_up_ = true;
        return {Region{}};
    }

    /// The regions without those that lie in another one.
    Regions aux_minimal(Regions in) {
        if (in.size() > kMaxRegions) {
            return give_up();
        }
        std::stable_sort(in.begin(), in.end(),
                         [](const Region &a, const Region &b) { return a.size() < b.size(); });
        Regions out;
        for (Region &r : in) {
            const bool inside = std::any_of(out.begin(), out.end(), [&](const Region &o) {
                return std::includes(r.begin(), r.end(), o.begin(), o.end());
            });
            if (!inside) {
                out.push_back(std::move(r));
            }
        }
        return out;
    }

    /// Whether the region has no factor vector in the box (proven by linprog).
    bool empty(const Region &r) const {
        std::size_t n = 0;
        for (const int i : r) {
            n = std::max(n, rows_[std::size_t(i)].C.size());
        }
        if (r.size() < 2 || n == 0) {
            return false;
        }
        LinProg lp;
        lp.n = int(n);
        lp.f.assign(n, 0.0);
        lp.lb.assign(n, -1.0);
        lp.ub.assign(n, 1.0);
        for (const int i : r) {
            std::vector<double> c = rows_[std::size_t(i)].C;
            c.resize(n, 0.0);
            lp.Aineq.insert(lp.Aineq.end(), c.begin(), c.end());
            lp.bineq.push_back(rows_[std::size_t(i)].d);
        }
        return linprog(lp).empty;
    }

    /// The pairwise intersections that are not empty.
    Regions aux_meet(const Regions &left, const Regions &right) {
        if (left.size() * right.size() > kMaxRegions) {
            return give_up();
        }
        Regions out;
        for (const Region &a : left) {
            for (const Region &b : right) {
                Region both;
                std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(both));
                if (!empty(both)) {
                    out.push_back(std::move(both));
                }
            }
        }
        return aux_minimal(std::move(out));
    }

    const Model &s_;
    Reach &reach_;
    std::size_t max_steps_;
    std::vector<Row> rows_;
    bool gave_up_ = false;
    std::map<std::string, Regions> cache_;
};


// Falsification -----------------------------------------------------------------------------------

/// Factors in the box outside every region (a row of each exceeded by kMargin), or none.
std::optional<std::vector<double>> aux_outside(const Regions &regions,
                                               const std::vector<Row> &rows) {
    std::size_t w = 0, choices = 0;
    for (const Region &r : regions) {
        if (r.empty()) {
            return std::nullopt;
        }
        choices += r.size();
        for (const int i : r) {
            w = std::max(w, rows[std::size_t(i)].C.size());
        }
    }
    if (regions.empty()) {
        return std::vector<double>();
    }
    // variables: the factors a, the margin s, one binary per row of a region
    const std::size_t nv = w + 1 + choices;
    MiLinProg mip;
    mip.lp.n = int(nv);
    mip.lp.f.assign(nv, 0.0);
    mip.lp.f[w] = -1;
    mip.lp.lb.assign(nv, 0.0);
    mip.lp.ub.assign(nv, 1.0);
    std::fill(mip.lp.lb.begin(), mip.lp.lb.begin() + std::ptrdiff_t(w), -1.0);
    mip.lp.lb[w] = kMargin;
    std::size_t z = w + 1;
    // one row per region row, and one binary of each region is set
    for (const Region &r : regions) {
        std::vector<double> one(nv, 0.0);
        for (const int i : r) {
            const Row &row = rows[std::size_t(i)];
            // z = 1: C a >= d + s
            const double big = aux_abs_sum(row.C) + std::abs(row.d) + 2;
            std::vector<double> line(nv, 0.0);
            for (std::size_t j = 0; j < row.C.size(); ++j) {
                line[j] = -row.C[j];
            }
            line[w] = 1;
            line[z] = big;
            mip.lp.Aineq.insert(mip.lp.Aineq.end(), line.begin(), line.end());
            mip.lp.bineq.push_back(big - row.d);
            one[z] = -1;
            mip.intcon.push_back(int(z));
            ++z;
        }
        mip.lp.Aineq.insert(mip.lp.Aineq.end(), one.begin(), one.end());
        mip.lp.bineq.push_back(-1);
    }
    // a solution, clipped to the box
    MiLinProgOptions options;
    options.max_nodes = 2000;
    const MiLinProgResult res = milinprog(mip, options);
    if (res.x.size() != nv) {
        return std::nullopt;
    }
    std::vector<double> a(res.x.begin(), res.x.begin() + std::ptrdiff_t(w));
    for (double &v : a) {
        v = std::clamp(v, -1.0, 1.0);
    }
    // checked: every region has a row that a exceeds
    for (const Region &r : regions) {
        const bool out = std::any_of(r.begin(), r.end(), [&](int i) {
            const Row &row = rows[std::size_t(i)];
            double v = 0;
            for (std::size_t j = 0; j < row.C.size(); ++j) {
                v += row.C[j] * a[j];
            }
            return v >= row.d + kMargin / 2;
        });
        if (!out) {
            return std::nullopt;
        }
    }
    return a;
}

/// The initial state and the piecewise constant input of the factors a.
Falsification aux_run_of(const Model &s, const Zonotope &U, const std::vector<double> &a,
                         double horizon, double dt, bool has_input) {
    // the initial state
    const auto factor = [&](std::size_t i) { return i < a.size() ? a[i] : 0.0; };
    std::vector<double> x0(std::size_t(s.px), 0.0);
    for (std::size_t i = 0; i < x0.size(); ++i) {
        x0[i] = factor(i);
    }
    const Tensor x = s.c0 + s.G0.matmul(Tensor::like(s.A, x0, {s.px, 1}));
    // the number of steps that the factors or the horizon need
    const auto q = std::size_t(U.generators().shape()[0]);
    const auto steps =
        std::max(std::size_t(std::ceil(horizon / dt - numerics::kStepCount)),
                 s.m > 0 ? (a.size() - std::min(a.size(), x0.size()) + std::size_t(s.m) - 1) /
                               std::size_t(s.m)
                         : std::size_t(0));
    // the input over every step, one factor per generator of U and step
    const std::vector<double> G = U.generators().data(), c = U.center().data();
    std::vector<double> u;
    const auto dim = std::size_t(U.dim());
    for (std::size_t k = 0; k < steps; ++k) {
        std::vector<double> uk = c;
        for (std::size_t j = 0; j < q && j < std::size_t(s.m); ++j) {
            const double v = factor(x0.size() + k * std::size_t(s.m) + j);
            for (std::size_t i = 0; i < dim; ++i) {
                uk[i] += G[j * dim + i] * v;
            }
        }
        u.insert(u.end(), uk.begin(), uk.end());
    }
    Falsification out{x, horizon};
    if (has_input) {
        out.input = Tensor::like(s.A, u, {int64_t(steps), int64_t(dim)});
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// The model of the system and its problem; refuses what the algorithm does not take.
Model aux_model(const LinearSys &sys, const ReachProblem<> &problem) {
    reject_unused(problem, Uses{});
    const Zonotope &R0 = *problem.initial_set, &U = *problem.input_set;
    Model s;
    s.A = sys.A();
    s.n = sys.dim();
    s.c0 = R0.center().expand_dims(-1);
    s.G0 = R0.generators().matrix_transpose();
    s.px = R0.generators().shape()[0];
    s.C = sys.C() ? *sys.C() : s.A.eye_like(s.n);
    s.p = s.C.shape()[0];
    s.k = sys.k() ? sys.k()->data() : std::vector<double>(std::size_t(s.p), 0.0);
    s.u_c = s.A.zeros_like({s.n, 1});
    s.GU = s.A.zeros_like({s.n, 0});
    // the input as its constant part and a matrix of its factors
    if (sys.B()) {
        s.u_c = sys.B()->matmul(U.center().expand_dims(-1));
        if (U.generators().shape()[0] > 0) {
            s.GU = sys.B()->matmul(U.generators().matrix_transpose());
        }
    }
    if (sys.c()) {
        s.u_c = s.u_c + sys.c()->reshape({s.n, 1});
    }
    s.m = s.GU.shape()[1];
    const bool input = U.center().abs().sum().item() != 0 || U.generators().abs().sum().item() != 0;
    if (sys.D() && sys.D()->abs().sum().item() != 0 && input) {
        CORA_FAIL(Error::not_supported,
                  "stl_kochdumper does not take a system whose output reads the input (D)");
    }
    return s;
}

/// The conjunction of the formulas.
Stl aux_formula(const std::vector<Specification> &specs) {
    std::optional<Stl> phi;
    for (const Specification &spec : specs) {
        if (spec.type() != SpecType::logic) {
            CORA_FAIL(Error::not_supported, "stl_kochdumper takes logic specifications only "
                                            "(Specification::logic)");
        }
        if (spec.time()) {
            CORA_FAIL(Error::not_supported,
                      "stl_kochdumper takes no time window of a specification: put it into the "
                      "formula");
        }
        phi = phi ? phi->and_(spec.formula()) : spec.formula();
    }
    return *phi;
}


// The passes --------------------------------------------------------------------------------------

/// The formula, its negation, both in negation normal form, and the time they reach.
struct Goal {
    Stl holds, fails;
    double horizon = 0;
};

/// The goal of the formulas; raises if they read a time past t_final.
Goal aux_goal(const std::vector<Specification> &specs, double t_final) {
    const Stl phi = aux_formula(specs);
    const double latest = phi.maximum_time();
    if (latest > t_final) {
        CORA_FAIL(Error::wrong_value,
                  "the formula reads the time " + std::to_string(latest) + ", past t_final");
    }
    return {phi.negation_normal_form(), phi.not_().negation_normal_form(),
            latest > 0 ? latest : t_final};
}

/// The first step size: two steps, and short enough for the Taylor series.
double aux_first_step(const Model &s, double horizon) {
    const double norm = s.A.abs().sum(1).max().item();
    double dt = horizon / 2;
    while (norm * dt > 1) {
        dt /= 2;
    }
    return dt;
}

/// The number of steps of size dt up to the horizon.
double aux_steps(double horizon, double dt) {
    return std::ceil(horizon / dt - numerics::kStepCount);
}

/// One pass with step dt: fills in the verdict; whether the passes end here.
bool aux_pass(const LinearSys &sys, const Model &s, const Zonotope &U, const Goal &goal, double dt,
              VerifyResult &res) {
    Reach reach(sys, s, dt);
    Checker check(s, reach, 2 * std::size_t(res.num_steps) + 4);
    // no factors violate the formula
    const Regions violated = check.violations(goal.holds.sampled_time(dt, StlNnf::given), 0);
    if (check.gave_up()) {
        return true;
    }
    if (violated.empty()) {
        res.verified = true;
        return true;
    }
    // factors that surely violate it: those that cannot violate its negation
    const Regions against = check.violations(goal.fails.sampled_time(dt, StlNnf::given), 0);
    if (check.gave_up()) {
        return true;
    }
    if (const auto a = aux_outside(against, check.rows())) {
        res.falsification = aux_run_of(s, U, *a, goal.horizon, dt, sys.B().has_value());
        return true;
    }
    return false;
}

/// The passes from the first step size on, each with half the step of the one before.
VerifyResult aux_passes(const LinearSys &sys, const Model &s, const Zonotope &U, const Goal &goal,
                        int max_steps) {
    VerifyResult res;
    for (double dt = aux_first_step(s, goal.horizon);
         aux_steps(goal.horizon, dt) <= double(max_steps); dt /= 2) {
        ++res.iterations;
        res.time_step = dt;
        res.num_steps = int(aux_steps(goal.horizon, dt));
        if (aux_pass(sys, s, U, goal, dt, res)) {
            break;
        }
    }
    return res;
}

} // namespace


// ===========================================  MAIN  =========================================== //

VerifyResult priv_verify_stl_kochdumper(const LinearSys &sys, const ReachProblem<> &problem,
                                        const std::vector<Specification> &specs,
                                        const alg::StlKochdumper &alg) {
    // 1. the model, the formulas and the first step size
    const auto start = std::chrono::steady_clock::now();
    const Model s = aux_model(sys, problem);
    const Goal goal = aux_goal(specs, problem.t_final);

    // 2. passes with half the step, until decided or too many steps
    VerifyResult res = aux_passes(sys, s, *problem.input_set, goal, alg.max_steps);

    // 3. the time taken
    res.computation_time = priv_seconds_since(start);
    return res;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
