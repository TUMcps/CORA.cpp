// priv_falsify_solve - the linear programs of the falsification at the grid times
//
// The program has the unknowns z = (x0, w_0, ..., w_{N-1}), the factors of the zonotopes that the
// initial state and the deviations lie in, and the distance d: x0 lies in the initial set, every
// deviation w_i in the input set, and the output y of a grid time in the window of a specification
// is bounded through it. An unsafe set gives min d with a_k y - d <= b_k for every row (the
// largest violation of a row, negative inside the set), a safe set gives, for each row k, the
// minimum of b_k - a_k y (negative outside the row). The result is the least optimum over the
// programs; an infeasible or unbounded program is skipped.
//
// Syntax:
//           FalsifySolution s = priv_falsify_solve(sys, problem, grid, specs, N);
//
// Inputs:
//           sys - the system
//           problem - the initial set and the input set
//           grid - the outputs at the grid times
//           specs - the windows and halfspaces
//           N - the number of input intervals
//
// Outputs:
//           s - the least robustness and the unknowns that attain it
//
// See also: priv_falsify_grid, linprog
//
// References: none (the method is a linear program per grid point)

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: global/functions/helper/dynamics/falsify/falsifySingleOpt.m
// CORA: global/functions/helper/dynamics/falsify/setContainmentEncoding.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/falsify/private/priv_falsify.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The program -------------------------------------------------------------------------------------

constexpr double kInf = std::numeric_limits<double>::infinity();

/// A linear program in rows of sparse coefficients, with variables added as they are needed.
struct Program {
    struct Row {
        std::vector<std::pair<int64_t, double>> a;
        double b = 0;
    };
    std::vector<double> lb, ub;
    std::vector<Row> ineq, eq;

    int64_t add_var(double lo, double hi) {
        lb.push_back(lo);
        ub.push_back(hi);
        return int64_t(lb.size()) - 1;
    }

    /// The program of the cost (dense over the variables).
    LinProg lp(const std::vector<double> &cost) const {
        // 1. the variables, the cost and the bounds
        const auto n = int(lb.size());
        LinProg out;
        out.n = n;
        out.f = cost;
        out.f.resize(size_t(n), 0.0);
        out.lb = lb;
        out.ub = ub;
        // 2. the inequalities as dense rows
        for (const Row &r : ineq) {
            const size_t at = out.Aineq.size();
            out.Aineq.resize(at + size_t(n), 0.0);
            for (const auto &[j, v] : r.a) {
                out.Aineq[at + size_t(j)] += v;
            }
            out.bineq.push_back(r.b);
        }
        // 3. the equalities as dense rows
        for (const Row &r : eq) {
            const size_t at = out.Aeq.size();
            out.Aeq.resize(at + size_t(n), 0.0);
            for (const auto &[j, v] : r.a) {
                out.Aeq[at + size_t(j)] += v;
            }
            out.beq.push_back(r.b);
        }
        return out;
    }
};


// The sets ----------------------------------------------------------------------------------------

/// The map d = M z + c of the point that has to lie in a set: M (d x vars), c (d).
struct Affine {
    FalsifyMat M;
    std::vector<double> c;
};

/// The row a . (M z + c) <= / = b of the set rows, a over d dimensions.
Program::Row aux_row(const Affine &f, const std::vector<double> &a, double rhs) {
    Program::Row r;
    double shift = 0;
    for (int64_t i = 0; i < f.M.rows; ++i) {
        shift += a[size_t(i)] * f.c[size_t(i)];
        for (int64_t j = 0; j < f.M.cols; ++j) {
            if (f.M.at(i, j) != 0.0) {
                r.a.emplace_back(j, a[size_t(i)] * f.M.at(i, j));
            }
        }
    }
    r.b = rhs - shift;
    return r;
}

/// The point lies in the zonotope c_z + G_z' beta, beta in [-1, 1]^p, the factors new variables.
std::vector<int64_t> aux_zonotope_factors(Program &P, const Tensor &center, const Tensor &G,
                                          const Affine &f) {
    const std::vector<double> cz = center.data(), g = G.data();
    const int64_t d = int64_t(cz.size()), p = G.shape()[0];
    std::vector<int64_t> beta;
    beta.reserve(size_t(p));
    for (int64_t i = 0; i < p; ++i) {
        beta.push_back(P.add_var(-1.0, 1.0));
    }
    // M z + c - c_z - G' beta = 0 per coordinate
    for (int64_t r = 0; r < d; ++r) {
        std::vector<double> e(size_t(d), 0.0);
        e[size_t(r)] = 1.0;
        Program::Row row = aux_row(f, e, cz[size_t(r)]);
        for (int64_t i = 0; i < p; ++i) {
            row.a.emplace_back(beta[size_t(i)], -g[size_t(i * d + r)]);
        }
        P.eq.push_back(std::move(row));
    }
    return beta;
}

/// The point lies in the halfspaces and equalities of a polytope.
void aux_contain_polytope(Program &P, const Polytope &S, const Affine &f) {
    // the rows of a matrix with offsets, as inequalities or equalities
    const Polytope::Constraints C = S.constraints();
    const auto rows = [&](const Tensor &A, const Tensor &b, bool equality) {
        if (A.numel() == 0) {
            return;
        }
        const std::vector<double> a = A.data(), bb = b.data();
        const int64_t d = A.shape().back();
        for (size_t k = 0; k < bb.size(); ++k) {
            const std::vector<double> row(a.begin() + std::ptrdiff_t(k) * d,
                                          a.begin() + std::ptrdiff_t(k + 1) * d);
            (equality ? P.eq : P.ineq).push_back(aux_row(f, row, bb[k]));
        }
    };
    // the halfspaces, then the equalities
    rows(C.A, C.b, false);
    rows(C.Ae, C.be, true);
}

/// The constraint that the point M z + c lies in the set S, by the class of S.
void aux_contain(Program &P, const Set &S, const Affine &f) {
    // a zonotope: new factors in [-1, 1]
    if (S.is<Zonotope>()) {
        const Zonotope &Z = S.as<Zonotope>();
        aux_zonotope_factors(P, Z.center(), Z.generators(), f);
    } else if (S.is<Interval>()) {
        // an interval: the bounds of every coordinate
        const Interval &I = S.as<Interval>();
        const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
        const auto d = int64_t(lo.size());
        for (int64_t r = 0; r < d; ++r) {
            std::vector<double> e(size_t(d), 0.0);
            e[size_t(r)] = 1.0;
            if (std::isfinite(hi[size_t(r)])) {
                P.ineq.push_back(aux_row(f, e, hi[size_t(r)]));
            }
            e[size_t(r)] = -1.0;
            if (std::isfinite(lo[size_t(r)])) {
                P.ineq.push_back(aux_row(f, e, -lo[size_t(r)]));
            }
        }
    } else if (S.is<Polytope>()) {
        // a polytope: its halfspaces and equalities
        aux_contain_polytope(P, S.as<Polytope>(), f);
    } else if (S.is<ConZonotope>()) {
        // a constrained zonotope: factors with the constraint A beta = b
        const ConZonotope &Z = S.as<ConZonotope>();
        const std::vector<int64_t> beta = aux_zonotope_factors(P, Z.c(), Z.generators(), f);
        const std::vector<double> A = Z.A().data(), b = Z.b().data();
        for (size_t k = 0; k < b.size(); ++k) {
            Program::Row row;
            row.b = b[k];
            for (size_t i = 0; i < beta.size(); ++i) {
                row.a.emplace_back(beta[i], A[k * beta.size() + i]);
            }
            P.eq.push_back(std::move(row));
        }
    } else if (S.is<ZonoBundle>()) {
        // a bundle: each of its zonotopes
        for (const Zonotope &Z : S.as<ZonoBundle>().zonotopes()) {
            aux_contain(P, Set(Z), f);
        }
    } else {
        CORA_FAIL(
            Error::not_supported,
            "the initial and input sets must be an Interval, Zonotope, Polytope, ConZonotope or "
            "ZonoBundle, got a " +
                S.class_name());
    }
}


// The programs ------------------------------------------------------------------------------------

/// The map of the variables themselves: the block of the initial state or of the deviation s.
Affine aux_block(int64_t vars, int64_t first, int64_t count) {
    Affine f{FalsifyMat(count, vars), std::vector<double>(size_t(count), 0.0)};
    for (int64_t i = 0; i < count; ++i) {
        f.M.at(i, first + i) = 1.0;
    }
    return f;
}

/// The program of the initial set and the input set.
Program aux_base(const LinearSys &sys, const FalsifyProblem &problem, int64_t vars, int64_t N) {
    const int64_t n = sys.dim(), m = sys.B() ? sys.B()->shape()[1] : 0;
    Program P;
    for (int64_t i = 0; i < vars; ++i) {
        P.add_var(-kInf, kInf);
    }
    aux_contain(P, *problem.initial_set, aux_block(vars, 0, n));
    if (m > 0 && problem.input_set) {
        for (int64_t s = 0; s < N; ++s) {
            aux_contain(P, *problem.input_set, aux_block(vars, n + s * m, m));
        }
    } else if (m > 0) {
        for (int64_t i = n; i < vars; ++i) {
            P.lb[size_t(i)] = P.ub[size_t(i)] = 0.0;
        }
    }
    return P;
}

/// The row a . (P z + c) as a map over the variables of one output.
std::vector<double> aux_along(const FalsifyOutput &o, const std::vector<double> &a, double &shift) {
    std::vector<double> coef(size_t(o.P.cols), 0.0);
    shift = 0;
    for (int64_t i = 0; i < o.P.rows; ++i) {
        shift += a[size_t(i)] * o.c[size_t(i)];
        for (int64_t j = 0; j < o.P.cols; ++j) {
            coef[size_t(j)] += a[size_t(i)] * o.P.at(i, j);
        }
    }
    return coef;
}

/// Solves one program; the robustness and the unknowns if it has an optimum.
bool aux_solve(const Program &P, const std::vector<double> &cost, double &value,
               std::vector<double> &z) {
    const LinProg lp = P.lp(cost);
    const LinProgResult r = linprog(lp, false);
    if (r.status != LinProgResult::Status::optimal || r.x.size() != std::size_t(lp.n)) {
        return false;
    }
    value = r.fval;
    z = r.x;
    return true;
}

/// An unsafe set at one output: min d with a_k y - d <= b_k.
bool aux_unsafe(const Program &base, const FalsifyOutput &o, const FalsifySpec &spec, double &r,
                std::vector<double> &z) {
    Program P = base;
    const int64_t d = P.add_var(-kInf, kInf);
    for (const FalsifyRow &row : spec.rows) {
        double shift = 0;
        const std::vector<double> coef = aux_along(o, row.a, shift);
        Program::Row out;
        for (size_t j = 0; j < coef.size(); ++j) {
            if (coef[j] != 0.0) {
                out.a.emplace_back(int64_t(j), coef[j]);
            }
        }
        out.a.emplace_back(d, -1.0);
        out.b = row.b - shift;
        P.ineq.push_back(std::move(out));
    }
    std::vector<double> cost(size_t(d) + 1, 0.0);
    cost[size_t(d)] = 1.0;
    return aux_solve(P, cost, r, z);
}

/// A safe set at one output: for each row, min of b_k - a_k y; the least over the rows.
void aux_safe(const Program &base, const FalsifyOutput &o, const FalsifySpec &spec,
              FalsifySolution &best) {
    for (const FalsifyRow &row : spec.rows) {
        double shift = 0;
        std::vector<double> cost = aux_along(o, row.a, shift);
        for (double &c : cost) {
            c = -c;
        }
        double value = 0;
        std::vector<double> z;
        if (aux_solve(base, cost, value, z) && row.b - shift + value < best.robustness) {
            best = {row.b - shift + value, std::move(z), true};
        }
    }
}

/// The least robustness over the specifications and the grid times in their windows.
FalsifySolution aux_least(const Program &base, double eps, const FalsifyGrid &grid,
                          const std::vector<FalsifySpec> &specs) {
    FalsifySolution best{kInf, {}, false};
    for (const FalsifySpec &spec : specs) {
        for (const FalsifyOutput &o : grid.outputs) {
            if (o.t < spec.t_lo - eps || o.t > spec.t_hi + eps) {
                continue;
            }
            // an unsafe set is one program, a safe set one per row
            double r = 0;
            std::vector<double> z;
            if (spec.unsafe && aux_unsafe(base, o, spec, r, z) && r < best.robustness) {
                best = {r, std::move(z), true};
            } else if (!spec.unsafe) {
                aux_safe(base, o, spec, best);
            }
        }
    }
    return best;
}

} // namespace


// ===========================================  MAIN  =========================================== //

FalsifySolution priv_falsify_solve(const LinearSys &sys, const FalsifyProblem &problem,
                                   const FalsifyGrid &grid, const std::vector<FalsifySpec> &specs,
                                   int64_t N) {
    // 1. the constraints of the initial state and the input deviations
    const Program base = aux_base(sys, problem, grid.variables, N);
    // 2. the least robustness over the specifications and the grid times in their windows
    return aux_least(base, priv_time_tol(sys, problem), grid, specs);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
