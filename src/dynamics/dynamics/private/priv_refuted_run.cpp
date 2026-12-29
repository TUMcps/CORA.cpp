// priv_refuted_run - whether a run is proved to violate a set of a specification
//
// A simulation shows a violation only up to its errors. Here the run is enclosed: in continuous
// time by the reach from its start state under its inputs, in discrete time by boxes, and for a
// linear system in discrete time without any rounding. The enclosure of the output must violate the
// set as a whole: lie in an unsafe set, or beyond one row of a safe one, compared exactly.
//
// Syntax:
//           ok = priv_refuted_run(sys, g, run, set);
//           ok = priv_refuted_run(f, g, run, set);
//           ok = priv_refuted_run(sys, run, set);
//
// Inputs:
//           sys - a nonlinear system, or a linear one in discrete time
//           f - the step as expressions of the states and the inputs
//           g - the output, too
//           run - the start state and the input of every step
//           set - the set of the specification
//
// Outputs:
//           ok - whether the violation is proved
//
// See also: falsify

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the certificate of falsify
// CORALean: ContDynamics/NonlinearSys/Operations/FalsifyTreesFloat.lean
// CORALean: ContDynamics/NonlinearSysDT/Operations/FalsifyDynExpr.lean
// CORALean: ContDynamics/LinearSysDT/Operations/FalsifyExact.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/dynamics/private/priv_refuted_run.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_sys/algorithms/error_bound.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"
#include "global/exact_rational.h"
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
using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The set -----------------------------------------------------------------------------------------

using Row = std::vector<double>;
using Exact = std::vector<ExactRational>;
using Trees = std::vector<DynExpr>;
using Boxes = std::vector<Iv>;

/// The least (largest) value of a x over the box, exact.
ExactRational aux_end(const Row &a, const Exact &lo, const Exact &hi, bool upper) {
    ExactRational sum;
    for (std::size_t j = 0; j < a.size(); ++j) {
        const ExactRational c = ExactRational::from_double(a[j]);
        const ExactRational x = c * lo[j], y = c * hi[j];
        sum = sum + ((x < y) == upper ? y : x);
    }
    return sum;
}

/// Whether every point of the box violates the set.
bool aux_refutes(const RefutedSet &set, const Exact &lo, const Exact &hi) {
    const HostH &H = set.H;
    const auto side = [](const Row &b, std::size_t i) { return ExactRational::from_double(b[i]); };
    // all rows of an unsafe set hold
    if (set.unsafe) {
        bool inside = H.Ae.empty();
        for (std::size_t i = 0; i < H.A.size() && inside; ++i) {
            inside = aux_end(H.A[i], lo, hi, true) <= side(H.b, i);
        }
        return inside;
    }
    // one row of a safe set fails
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        if (side(H.b, i) < aux_end(H.A[i], lo, hi, false)) {
            return true;
        }
    }
    for (std::size_t i = 0; i < H.Ae.size(); ++i) {
        if (side(H.be, i) < aux_end(H.Ae[i], lo, hi, false) ||
            aux_end(H.Ae[i], lo, hi, true) < side(H.be, i)) {
            return true;
        }
    }
    return false;
}

/// The same for a box of doubles; false if it is not finite.
bool aux_refutes(const RefutedSet &set, const Boxes &box) {
    Exact lo, hi;
    for (const Iv &b : box) {
        if (!std::isfinite(b.lo) || !std::isfinite(b.hi)) {
            return false;
        }
        lo.push_back(ExactRational::from_double(b.lo));
        hi.push_back(ExactRational::from_double(b.hi));
    }
    return aux_refutes(set, lo, hi);
}


// The expressions ---------------------------------------------------------------------------------

/// The trees of the expressions; none if one has an operation without a tree.
std::optional<Trees> aux_trees(const std::vector<Expr> &rows) {
    Trees out;
    for (const Expr &e : rows) {
        const std::optional<DynExpr> tree = priv_dyn_expr(e);
        if (!tree) {
            return std::nullopt;
        }
        out.push_back(*tree);
    }
    return out;
}

/// Whether every tree is certainly defined on the box.
bool aux_regular(const Trees &f, const Boxes &box) {
    DynRanges ranges;
    return std::all_of(f.begin(), f.end(),
                       [&](const DynExpr &e) { return priv_dyn_regular(e, box, ranges); });
}

/// The ranges of the trees over the box; none if one is not certainly defined there.
std::optional<Boxes> aux_ranges(const Trees &f, const Boxes &box) {
    if (!aux_regular(f, box)) {
        return std::nullopt;
    }
    DynRanges ranges;
    Boxes out;
    out.reserve(f.size());
    for (const DynExpr &e : f) {
        out.push_back(priv_dyn_range(e, box, ranges));
    }
    return out;
}

/// The box X of the states with the input u behind it.
Boxes aux_with_input(Boxes X, const Row &u) {
    for (const double v : u) {
        X.push_back({v, v});
    }
    return X;
}

/// The sum with v[from + j] z[j], the zeros left out.
Expr aux_add_row(Expr sum, const Row &v, std::size_t from, const std::vector<Expr> &z) {
    for (std::size_t j = 0; j < z.size() && !v.empty(); ++j) {
        if (v[from + j] != 0.0) {
            sum = sum + Expr(v[from + j]) * z[j];
        }
    }
    return sum;
}


// Continuous time ---------------------------------------------------------------------------------

/// The box of a zonotope.
Boxes aux_box(const Zonotope &Z) {
    const Interval I = Z.interval();
    const Row lo = I.inf().data(), hi = I.sup().data();
    Boxes out;
    for (std::size_t i = 0; i < lo.size(); ++i) {
        out.push_back({lo[i], hi[i]});
    }
    return out;
}

/// Whether the trees are regular on the box, 2^-10 wider on every side.
bool aux_regular_about(const Trees &f, const Boxes &box, const Row &u) {
    const double delta = std::ldexp(1.0, -10);
    Boxes wide;
    for (const Iv &b : box) {
        wide.push_back({b.lo - delta, b.hi + delta});
        // beyond 2^43 the width is lost
        if (!(wide.back().lo < b.lo && b.hi < wide.back().hi)) {
            return false;
        }
    }
    return aux_regular(f, aux_with_input(std::move(wide), u));
}

/// The set at the end of the run; none if f is not regular about a step.
std::optional<Zonotope> aux_end_set(const NonlinearSys &sys, const Trees &f, const HeldRun &run) {
    alg::Linearization alg = priv_refuting_reach();
    Zonotope R(run.x0, run.x0.zeros_like({0, sys.dim()}));
    std::optional<NonlinearStep> step;
    for (std::size_t k = 0; k < run.dt.size(); ++k) {
        alg.time_step = run.dt[k];
        const auto m = int64_t(run.u[k].size());
        const Tensor u = Tensor::like(run.x0, run.u[k], {m});
        const std::optional<Zonotope> U =
            m > 0 ? std::optional<Zonotope>(Zonotope(u, u.zeros_like({0, m}))) : std::nullopt;
        step = step ? sys.post(*step, U, alg) : sys.init_reach(R, U, alg);
        if (!aux_regular_about(f, aux_box(step->time_interval), run.u[k])) {
            return std::nullopt;
        }
    }
    return step ? step->time_point : R;
}

/// The set at the end of the run; none if a step fails too.
std::optional<Zonotope> aux_reached(const NonlinearSys &sys, const Trees &f, const HeldRun &run) {
    try {
        return aux_end_set(sys, f, run);
    } catch (const Error &e) {
        if (e.id() != Error::reach_set_explosion && e.id() != Error::out_of_domain &&
            e.id() != Error::not_converged) {
            std::rethrow_exception(std::current_exception());
        }
        return std::nullopt;
    }
}

/// The largest row sum of the Jacobian at the point: the rate of the system.
double aux_rate(const NonlinearSys &sys, const Tensor &x0, const Row &u) {
    const Tensor in = Tensor::like(x0, u, {int64_t(u.size())});
    const Tensor J = priv_jacobians(sys, x0, u.empty() ? std::nullopt : std::optional(in)).x;
    return J.numel() == 0 ? 0.0 : J.abs().sum(-1).max().item();
}

/// The steps of a piece of the length and the rate: the state moves a quarter of its size in each,
/// or less if finer.
std::size_t aux_steps(double length, double rate, int finer) {
    constexpr double most = 100000.0;
    return std::size_t(std::clamp(std::ceil(length * rate * 4.0) * finer, double(finer), most));
}


// Discrete time -----------------------------------------------------------------------------------

/// The box of the last output of x+ = f(x, u); none if a step or an output is not certainly
/// defined.
std::optional<Boxes> aux_last_output(const Trees &f, const Trees &g, const HeldRun &run) {
    Boxes X;
    for (const double v : run.x0.data()) {
        X.push_back({v, v});
    }
    for (std::size_t k = 0;; ++k) {
        const Boxes Z = aux_with_input(X, run.u[k]);
        const std::optional<Boxes> Y = aux_ranges(g, Z);
        if (!Y || k + 1 == run.u.size()) {
            return Y;
        }
        const std::optional<Boxes> next = aux_ranges(f, Z);
        if (!next) {
            return std::nullopt;
        }
        X = *next;
    }
}

/// The numbers of M x + N u + c; without M the states.
struct Affine {
    Affine(const std::optional<Tensor> &M, const std::optional<Tensor> &N,
           const std::optional<Tensor> &c, std::size_t n)
        : rows(M ? std::size_t(M->size(0)) : n), a(M ? M->data() : Row()), b(N ? N->data() : Row()),
          d(c ? c->data() : Row()) {}
    std::size_t rows;
    Row a, b, d;

    /// The exact value.
    Exact operator()(const Exact &x, const Row &u) const {
        Exact out(rows);
        for (std::size_t i = 0; i < rows; ++i) {
            out[i] = a.empty() ? x[i] : ExactRational();
            for (std::size_t j = 0; j < x.size() && !a.empty(); ++j) {
                out[i] = out[i] + ExactRational::from_double(a[i * x.size() + j]) * x[j];
            }
            for (std::size_t j = 0; j < u.size() && !b.empty(); ++j) {
                out[i] = out[i] + ExactRational::from_double(b[i * u.size() + j]) *
                                      ExactRational::from_double(u[j]);
            }
            out[i] = d.empty() ? out[i] : out[i] + ExactRational::from_double(d[i]);
        }
        return out;
    }

    /// The rows as expressions.
    std::vector<Expr> expressions(const std::vector<Expr> &x, const std::vector<Expr> &u) const {
        std::vector<Expr> out;
        for (std::size_t i = 0; i < rows; ++i) {
            Expr row = a.empty() ? x[i] : aux_add_row(Expr(0.0), a, i * x.size(), x);
            row = aux_add_row(row, b, i * u.size(), u);
            out.push_back(d.empty() ? row : row + Expr(d[i]));
        }
        return out;
    }
};

/// The rows of the inputs, one per piece.
std::vector<Row> aux_pieces(const Row &u, std::size_t pieces) {
    const std::size_t m = u.size() / pieces;
    std::vector<Row> out;
    out.reserve(pieces);
    for (std::size_t i = 0; i < pieces; ++i) {
        out.emplace_back(u.begin() + std::ptrdiff_t(i * m),
                         u.begin() + std::ptrdiff_t((i + 1) * m));
    }
    return out;
}

/// The times from and to of a piece.
struct Segment {
    double from;
    double to;
};

/// The run with count more steps over a piece under the input u, none if the piece is empty.
void aux_append(HeldRun &run, const Segment &piece, const Row &u, std::size_t count) {
    if (piece.from < piece.to) {
        run.u.insert(run.u.end(), count, u);
        run.dt.insert(run.dt.end(), count, (piece.to - piece.from) / double(count));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Expr> priv_affine_rows(const std::optional<Tensor> &M, const std::optional<Tensor> &N,
                                   const std::optional<Tensor> &c, int64_t n, int64_t m) {
    // 1. the variables
    std::vector<Expr> x, u;
    // 2. the states, then the inputs
    for (int64_t j = 0; j < n + m; ++j) {
        (j < n ? x : u).push_back(Expr::var(int(j)));
    }
    // 3. the rows
    return Affine(M, N, c, std::size_t(n)).expressions(x, u);
}

alg::Linearization priv_refuting_reach() {
    // 1. the steps with the error loop, whose sets hold every run
    alg::Linearization alg;
    alg.linear_step = alg::LinearStep::closed_form;
    // 2. the bound of the error over the whole step
    alg.error_bound = alg::ErrorBound::loop;
    // 3. orders that leave little beside the rounding for a point
    alg.taylor_terms = 8;
    // 4. of the zonotopes too
    alg.zonotope_order = 20;
    // 5. the options
    return alg;
}

bool priv_refuted_run(const NonlinearSys &sys, const std::vector<Expr> &g, const HeldRun &run,
                      const RefutedSet &set) {
    // 1. the trees of the system and of the output
    const std::optional<Trees> f = aux_trees(sys.expressions()), out = aux_trees(g);
    // 2. the set at the end
    const std::optional<Zonotope> R = f && out ? aux_reached(sys, *f, run) : std::nullopt;
    // 3. the box of the output there
    const std::optional<Boxes> Y =
        R ? aux_ranges(*out, aux_with_input(aux_box(*R), run.u.back())) : std::nullopt;
    // 4. all of it violates the set
    return Y && aux_refutes(set, *Y);
}

bool priv_refuted_run(const std::vector<Expr> &f, const std::vector<Expr> &g, const HeldRun &run,
                      const RefutedSet &set) {
    // 1. the trees of the step and of the output
    const std::optional<Trees> step = aux_trees(f), out = aux_trees(g);
    // 2. the box of the last output
    const std::optional<Boxes> Y = step && out ? aux_last_output(*step, *out, run) : std::nullopt;
    // 3. all of it violates the set
    return Y && aux_refutes(set, *Y);
}

bool priv_refuted_run(const LinearSysDT &sys, const HeldRun &run, const RefutedSet &set) {
    // 1. the step and the output
    const auto n = std::size_t(sys.dim());
    const Affine step(sys.A(), sys.B(), sys.c(), n), output(sys.C(), sys.D(), sys.k(), n);
    // 2. the state
    Exact x;
    // 3. at the start
    for (const double v : run.x0.data()) {
        x.push_back(ExactRational::from_double(v));
    }
    // 4. the states, step by step
    for (std::size_t k = 0; k + 1 < run.u.size(); ++k) {
        x = step(x, run.u[k]);
    }
    // 5. the output at the end
    const Exact y = output(x, run.u.back());
    // 6. it violates the set
    return aux_refutes(set, y, y);
}


// Runs from inputs held over pieces ---------------------------------------------------------------

HeldRun priv_held_run(const NonlinearSys &sys, const Tensor &x0, const std::vector<double> &tu,
                      const std::vector<double> &u, double start, double end, int finer) {
    // 1. the inputs of the pieces
    const std::vector<Row> inputs = aux_pieces(u, tu.size());
    // 2. the rate of the system at the start
    const double rate = aux_rate(sys, x0, inputs.front());
    // 3. the steps of every piece before the end
    HeldRun run{x0, {}, {}};
    std::size_t i = 0; // the piece
    // 4. piece by piece
    for (; i < tu.size() && (i == 0 || tu[i] <= end); ++i) {
        // a. the times of the piece
        const Segment piece{std::max(tu[i], start),
                            i + 1 < tu.size() ? std::min(tu[i + 1], end) : end};
        // b. its steps, with its input
        aux_append(run, piece, inputs[i], aux_steps(piece.to - piece.from, rate, finer));
    }
    // 5. the input that the output reads: that of the last piece
    run.u.push_back(inputs[i - 1]);
    // 6. the run
    return run;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
