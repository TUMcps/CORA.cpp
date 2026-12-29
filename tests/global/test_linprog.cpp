// test_linprog - the simplex linear program solver: known optima, statuses, random programs
//
// The solver only suggests: linprog checks its answers. Its properties are tested against a
// reference in exact rationals, Fourier-Motzkin elimination of every variable but the cost: the
// status (optimal, infeasible, unbounded), the optimum, the feasibility of x, the signs of the
// multipliers and the duality gap, on small programs with integer data (degenerate vertices,
// repeated and zero rows, free and fixed variables, no rows, one variable) and on the same programs
// with rows and variables scaled by powers of two. With tiny and huge coefficients the solver's
// absolute tolerances may give a wrong answer; there the certificates must not contradict the
// reference.

// Authors:       Claude Sonnet 5.5
// Written:       30-September-2026
// Last update:   22-December-2026
// Reviewed:      ---

// PROPERTY: coracpp/global/linprog
// PROPERTY: coracpp/global/linprog_scale_rows
// PROPERTY: coracpp/global/linprog_unchecked
// PROPERTY: coracpp/global/linprog_simplex

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "global/exact_rational.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using test::check;
using Status = LinProgResult::Status;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The minimum of f'x over {Ax <= b} in the plane by checking every vertex (a bounded program).
double brute_force(const std::vector<double> &f, const std::vector<double> &A,
                   const std::vector<double> &b) {
    const int m = static_cast<int>(b.size());
    double best = 1e300;
    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            const double det = A[2 * i] * A[2 * j + 1] - A[2 * i + 1] * A[2 * j];
            if (std::abs(det) < 1e-12) {
                continue;
            }
            const double x = (b[i] * A[2 * j + 1] - A[2 * i + 1] * b[j]) / det;
            const double y = (A[2 * i] * b[j] - b[i] * A[2 * j]) / det;
            bool ok = true;
            for (int k = 0; k < m; ++k) {
                ok = ok && A[2 * k] * x + A[2 * k + 1] * y <= b[k] + 1e-9;
            }
            if (ok) {
                best = std::min(best, f[0] * x + f[1] * y);
            }
        }
    }
    return best;
}

void known_programs() {
    // max x + y (min -x - y) s.t. x + 2y <= 4, 3x + y <= 6, x, y >= 0: optimum at (1.6, 1.2).
    LinProg lp;
    lp.n = 2;
    lp.f = {-1, -1};
    lp.Aineq = {1, 2, 3, 1};
    lp.bineq = {4, 6};
    lp.lb = {0, 0};
    LinProgResult r = linprog(lp);
    check(r.status == Status::optimal && test::close(r.fval, -2.8, 1e-9), "textbook maximum");
    check(test::close(r.x[0], 1.6) && test::close(r.x[1], 1.2), "textbook maximizer");

    // equality and free variables: min x s.t. x - y = 1, y = 3 (x free) -> x = 4.
    LinProg eq;
    eq.n = 2;
    eq.f = {1, 0};
    eq.Aeq = {1, -1, 0, 1};
    eq.beq = {1, 3};
    r = linprog(eq);
    check(r.status == Status::optimal && test::close(r.fval, 4.0), "equalities, free variables");

    // upper bounds only: min -x s.t. x <= 2 (as a bound), x free below -> -2.
    LinProg ub;
    ub.n = 1;
    ub.f = {-1};
    ub.ub = {2};
    r = linprog(ub);
    check(r.status == Status::optimal && test::close(r.fval, -2.0), "upper bound only");

    // infeasible: x >= 1 and x <= 0.
    LinProg inf;
    inf.n = 1;
    inf.f = {1};
    inf.Aineq = {-1, 1};
    inf.bineq = {-1, 0};
    check(linprog(inf).status == Status::infeasible, "infeasible program");

    // unbounded: min -x, x >= 0.
    LinProg unb;
    unb.n = 1;
    unb.f = {-1};
    unb.lb = {0};
    check(linprog(unb).status == Status::unbounded, "unbounded program");

    // a redundant equality and a degenerate vertex.
    LinProg deg;
    deg.n = 2;
    deg.f = {-1, -1};
    deg.Aineq = {1, 0, 0, 1, 1, 1};
    deg.bineq = {1, 1, 2};
    deg.Aeq = {1, 1, 2, 2};
    deg.beq = {2, 4};
    deg.lb = {0, 0};
    r = linprog(deg);
    check(r.status == Status::optimal && test::close(r.fval, -2.0), "redundant equality");

    check(test::throws([] {
              LinProg bad;
              bad.n = 1;
              bad.f = {1};
              bad.lb = {2};
              bad.ub = {1};
              linprog(bad);
          }),
          "a lower bound above its upper bound is refused");
}

// random planar programs
void random_planar_programs() {
    Rng rng(3);
    for (int trial = 0; trial < 200; ++trial) {
        // A box around the origin plus random cuts: bounded, feasible (the origin is inside).
        const int cuts = 1 + trial % 6;
        std::vector<double> A{1, 0, -1, 0, 0, 1, 0, -1}, b{3, 3, 3, 3};
        for (int c = 0; c < cuts; ++c) {
            std::vector<double> d = test::random_direction(rng, 2);
            A.push_back(d[0]);
            A.push_back(d[1]);
            b.push_back(0.5 + std::abs(d[0]));
        }
        std::vector<double> f = test::random_direction(rng, 2);
        LinProg lp;
        lp.n = 2;
        lp.f = f;
        lp.Aineq = A;
        lp.bineq = b;
        const LinProgResult r = linprog(lp);
        check(r.status == Status::optimal && std::abs(r.fval - brute_force(f, A, b)) < 1e-7,
              "random planar program " + std::to_string(trial));
    }
}

// The multipliers of the optimal basis: known ones, and strong duality on random programs.
void multipliers() {
    // x >= 1 as -x <= -1 (a negative right-hand side: the row is flipped inside): lambda = 1
    LinProg low;
    low.n = 1;
    low.f = {1};
    low.Aineq = {-1};
    low.bineq = {-1};
    LinProgResult r = linprog(low);
    check(r.status == Status::optimal && r.dual_ineq.size() == 1 && r.dual_eq.empty() &&
              test::close(r.dual_ineq[0], 1.0),
          "the multiplier of a row with a negative right-hand side");
    // min x s.t. x - y = 1, y = 3: stationarity in x gives mu_1 = -1, in y mu_2 = mu_1
    LinProg eq;
    eq.n = 2;
    eq.f = {1, 0};
    eq.Aeq = {1, -1, 0, 1};
    eq.beq = {1, 3};
    r = linprog(eq);
    check(r.status == Status::optimal && r.dual_eq.size() == 2 && test::close(r.dual_eq[0], -1.0) &&
              test::close(r.dual_eq[1], -1.0),
          "the multipliers of equalities");
    // a row that does not bind has multiplier 0: min x s.t. x <= 5, x >= 0
    LinProg slack;
    slack.n = 1;
    slack.f = {1};
    slack.Aineq = {1};
    slack.bineq = {5};
    slack.lb = {0};
    r = linprog(slack);
    check(r.status == Status::optimal && test::close(r.dual_ineq[0], 0.0), "a slack row");

    // random programs: the dual value -l'b - m'beq - |f + A'l + Aeq'm|_1 is the optimum
    Rng rng(11);
    const auto uniform = [&](double lo, double hi) {
        double x = 0.0;
        rng.uniform(&x, 1, lo, hi);
        return x;
    };
    for (int trial = 0; trial < 100; ++trial) {
        // three variables, some rows and one equality
        const int n = 3, rows = 2 + trial % 3;
        LinProg lp;
        lp.n = n;
        lp.f = test::random_direction(rng, n);
        for (int i = 0; i < rows; ++i) {
            const std::vector<double> a = test::random_direction(rng, n);
            lp.Aineq.insert(lp.Aineq.end(), a.begin(), a.end());
            lp.bineq.push_back(uniform(-0.2, 0.8));
        }
        const std::vector<double> e = test::random_direction(rng, n);
        lp.Aeq = e;
        lp.beq = {uniform(-0.3, 0.3)};
        lp.lb.assign(std::size_t(n), -1.0);
        lp.ub.assign(std::size_t(n), 1.0);
        r = linprog(lp);
        if (r.status != Status::optimal) {
            continue;
        }
        // the dual value over the box [-1, 1]^n
        double dual = 0.0;
        bool signs = true;
        for (int i = 0; i < rows; ++i) {
            dual -= r.dual_ineq[std::size_t(i)] * lp.bineq[std::size_t(i)];
            signs = signs && r.dual_ineq[std::size_t(i)] > -1e-9;
        }
        dual -= r.dual_eq[0] * lp.beq[0];
        // the residual of the stationarity condition, paid by the box
        for (int j = 0; j < n; ++j) {
            double g = lp.f[std::size_t(j)] + r.dual_eq[0] * e[std::size_t(j)];
            for (int i = 0; i < rows; ++i) {
                g += r.dual_ineq[std::size_t(i)] *
                     lp.Aineq[std::size_t(i) * std::size_t(n) + std::size_t(j)];
            }
            dual -= std::abs(g);
        }
        check(signs && std::abs(dual - r.fval) < 1e-7, "strong duality " + std::to_string(trial));
    }
}

/// The costs form gives, for each cost, the very result of linprog with that cost (bit for bit,
/// the multipliers too), on programs with inequalities, equalities and bounds.
void shared_phase_one() {
    Rng rng(7);
    for (int trial = 0; trial < 20; ++trial) {
        const int n = 4 + trial % 5, rows = 3 + trial % 4;
        LinProg lp;
        lp.n = n;
        // random rows, equalities and the unit box
        lp.Aineq.assign(std::size_t(rows) * std::size_t(n), 0.0);
        lp.bineq.assign(std::size_t(rows), 0.0);
        for (double &x : lp.Aineq) {
            rng.uniform(&x, 1, -0.5, 0.5);
        }
        for (double &x : lp.bineq) {
            rng.uniform(&x, 1, 0.5, 1.5);
        }
        lp.Aeq.assign(2 * std::size_t(n), 0.0);
        for (double &x : lp.Aeq) {
            rng.uniform(&x, 1, -0.5, 0.5);
        }
        lp.beq = {0.1, -0.05};
        lp.lb.assign(std::size_t(n), -1.0);
        lp.ub.assign(std::size_t(n), 1.0);
        std::vector<std::vector<double>> costs(4, std::vector<double>(std::size_t(n)));
        for (auto &f : costs) {
            for (double &x : f) {
                rng.uniform(&x, 1, -0.5, 0.5);
            }
        }
        // together and one by one
        const std::vector<LinProgResult> together = linprog(lp, costs);
        bool same = together.size() == costs.size();
        for (std::size_t k = 0; same && k < costs.size(); ++k) {
            lp.f = costs[k];
            const LinProgResult one = linprog(lp);
            same = one.status == together[k].status && one.x == together[k].x &&
                   one.dual_ineq == together[k].dual_ineq && one.dual_eq == together[k].dual_eq &&
                   (one.fval == together[k].fval ||
                    (std::isnan(one.fval) && std::isnan(together[k].fval)));
        }
        check(same, "costs together equal one by one " + std::to_string(trial));
    }
    // an infeasible program is infeasible for every cost
    LinProg none;
    none.n = 1;
    none.Aeq = {1.0};
    none.beq = {5.0};
    none.lb = {0.0};
    none.ub = {1.0};
    for (const LinProgResult &r : linprog(none, {{1.0}, {-1.0}})) {
        check(r.status == Status::infeasible, "infeasible for every cost");
    }
}

/// A program without variables is refused, and the message names linprog.
void no_variables() {
    check(test::refuses([] { linprog(LinProg{}); }, Error::wrong_value, "linprog"),
          "a program without variables");
    check(test::refuses([] { linprog(LinProg{}, std::vector<std::vector<double>>{{}}); },
                        Error::wrong_value, "linprog"),
          "a program without variables, with costs");
}


// The rational reference --------------------------------------------------------------------------

using Q = ExactRational;
constexpr double kInf = std::numeric_limits<double>::infinity();

/// A row a'x <= r of the reference (the last entry of a: the cost's variable).
struct Row {
    std::vector<Q> a;
    Q r;
};

/// What the reference knows of a program: a feasible point exists, and the optimum (none:
/// unbounded).
struct Reference {
    bool feasible = false;
    std::optional<Q> optimum;
};

/// The row divided by the magnitude of its first nonzero entry (rows that repeat become equal).
void aux_normalize(Row &row) {
    for (const Q &v : row.a) {
        if (!v.is_zero()) {
            const Q s = v < Q(0) ? -v : v;
            for (Q &w : row.a) {
                w = w / s;
            }
            row.r = row.r / s;
            return;
        }
    }
}

/// The rows without the variable c: every pair of a lower and an upper bound of it combined; of
/// rows with the same left-hand side only the tightest stays.
std::vector<Row> aux_eliminate(const std::vector<Row> &rows, std::size_t c) {
    std::vector<Row> out;
    const auto keep = [&](Row row) {
        aux_normalize(row);
        for (Row &old : out) {
            if (old.a == row.a) {
                old.r = row.r < old.r ? row.r : old.r;
                return;
            }
        }
        out.push_back(std::move(row));
    };
    for (const Row &up : rows) {
        if (up.a[c].is_zero()) {
            keep(up);
            continue;
        }
        if (up.a[c] < Q(0)) {
            continue;
        }
        for (const Row &low : rows) {
            if (!(low.a[c] < Q(0))) {
                continue;
            }
            // up / up_c + low / -low_c: the variable cancels
            Row row;
            for (std::size_t j = 0; j < up.a.size(); ++j) {
                row.a.push_back(up.a[j] / up.a[c] - low.a[j] / low.a[c]);
            }
            row.r = up.r / up.a[c] - low.r / low.a[c];
            keep(std::move(row));
        }
    }
    return out;
}

/// The exact status and optimum of a program: t = f'x as a further variable, all others
/// eliminated; what is left bounds t.
Reference aux_reference(const LinProg &lp) {
    const std::size_t n = std::size_t(lp.n);
    std::vector<Row> rows;
    const auto add = [&](const std::vector<Q> &a, const Q &r, bool both) {
        rows.push_back({a, r});
        if (both) {
            std::vector<Q> minus;
            minus.reserve(a.size());
            for (const Q &v : a) {
                minus.push_back(-v);
            }
            rows.push_back({minus, -r});
        }
    };
    const auto matrix = [&](const std::vector<double> &A, const std::vector<double> &b, bool both) {
        for (std::size_t i = 0; i < b.size(); ++i) {
            std::vector<Q> a(n + 1);
            for (std::size_t j = 0; j < n; ++j) {
                a[j] = Q::from_double(A[i * n + j]);
            }
            add(a, Q::from_double(b[i]), both);
        }
    };
    matrix(lp.Aineq, lp.bineq, false);
    matrix(lp.Aeq, lp.beq, true);
    // the finite bounds
    for (std::size_t j = 0; j < n; ++j) {
        std::vector<Q> a(n + 1);
        if (!lp.ub.empty() && std::isfinite(lp.ub[j])) {
            a[j] = Q(1);
            add(a, Q::from_double(lp.ub[j]), false);
        }
        if (!lp.lb.empty() && std::isfinite(lp.lb[j])) {
            a[j] = Q(-1);
            add(a, -Q::from_double(lp.lb[j]), false);
        }
    }
    // f'x - t = 0
    std::vector<Q> cost(n + 1);
    for (std::size_t j = 0; j < n; ++j) {
        cost[j] = Q::from_double(lp.f[j]);
    }
    cost[n] = Q(-1);
    add(cost, Q(0), true);
    for (std::size_t j = 0; j < n; ++j) {
        rows = aux_eliminate(rows, j);
    }
    // the bounds of t, and the rows 0 <= r
    Reference ref;
    std::optional<Q> low, up;
    for (const Row &row : rows) {
        if (row.a[n].is_zero()) {
            if (row.r < Q(0)) {
                return ref;
            }
            continue;
        }
        const Q v = row.r / row.a[n];
        if (row.a[n] < Q(0)) {
            low = !low || *low < v ? v : *low;
        } else {
            up = !up || v < *up ? v : *up;
        }
    }
    ref.feasible = !low || !up || *low <= *up;
    ref.optimum = ref.feasible ? low : std::nullopt;
    return ref;
}

/// The magnitude of a rational.
Q aux_abs(const Q &v) { return v < Q(0) ? -v : v; }

/// a'x - r of row i, exactly, and the size of its terms (at least 1).
std::pair<Q, Q> aux_residual(const std::vector<double> &A, double r, std::size_t i,
                             const std::vector<double> &x) {
    Q s = -Q::from_double(r), size = Q(1) + aux_abs(s);
    for (std::size_t j = 0; j < x.size(); ++j) {
        const Q v = Q::from_double(A[i * x.size() + j]) * Q::from_double(x[j]);
        s = s + v;
        size = size + aux_abs(v);
    }
    return {s, size};
}

/// The solver's answer against the reference: the status, the feasibility of x, the optimum, and
/// the multipliers' signs and dual value, every sum in exact arithmetic; tol is relative to the
/// size of a sum's terms.
void aux_compare(const LinProg &lp, const Reference &ref, const std::string &what, double tol) {
    const LinProgResult r = linprog(lp);
    const Status expected = !ref.feasible ? Status::infeasible
                            : ref.optimum ? Status::optimal
                                          : Status::unbounded;
    check(r.status == expected, what + ": the status of the reference");
    if (r.status != Status::optimal || expected != Status::optimal) {
        return;
    }
    const Q eps = Q::from_double(tol);
    const std::size_t n = std::size_t(lp.n);
    // primal feasibility
    bool feasible = r.x.size() == n;
    for (std::size_t i = 0; i < lp.bineq.size(); ++i) {
        const auto [s, size] = aux_residual(lp.Aineq, lp.bineq[i], i, r.x);
        feasible = feasible && s <= eps * size;
    }
    for (std::size_t i = 0; i < lp.beq.size(); ++i) {
        const auto [s, size] = aux_residual(lp.Aeq, lp.beq[i], i, r.x);
        feasible = feasible && aux_abs(s) <= eps * size;
    }
    for (std::size_t j = 0; j < n; ++j) {
        const double slack = tol * (1.0 + std::abs(r.x[j]));
        feasible = feasible && (lp.lb.empty() || r.x[j] >= lp.lb[j] - slack) &&
                   (lp.ub.empty() || r.x[j] <= lp.ub[j] + slack);
    }
    check(feasible, what + ": x is feasible");
    // the optimum
    const Q size = Q(1) + aux_abs(*ref.optimum);
    check(aux_abs(Q::from_double(r.fval) - *ref.optimum) <= eps * size, what + ": the optimum");
    // dual feasibility: signs, and a reduced cost only where a bound pays it; then the dual value
    bool dual = r.dual_ineq.size() == lp.bineq.size() && r.dual_eq.size() == lp.beq.size();
    Q value;
    for (std::size_t i = 0; dual && i < lp.bineq.size(); ++i) {
        dual = r.dual_ineq[i] >= -tol;
        value = value - Q::from_double(r.dual_ineq[i]) * Q::from_double(lp.bineq[i]);
    }
    for (std::size_t i = 0; dual && i < lp.beq.size(); ++i) {
        value = value - Q::from_double(r.dual_eq[i]) * Q::from_double(lp.beq[i]);
    }
    // the reduced cost of each variable, paid by its bound
    for (std::size_t j = 0; dual && j < n; ++j) {
        Q g = Q::from_double(lp.f[j]), terms = Q(1) + aux_abs(g);
        for (std::size_t i = 0; i < lp.bineq.size() + lp.beq.size(); ++i) {
            const bool ineq = i < lp.bineq.size();
            const std::size_t k = ineq ? i : i - lp.bineq.size();
            const Q v = Q::from_double(ineq ? r.dual_ineq[k] : r.dual_eq[k]) *
                        Q::from_double(ineq ? lp.Aineq[k * n + j] : lp.Aeq[k * n + j]);
            g = g + v;
            terms = terms + aux_abs(v);
        }
        const double at =
            Q(0) <= g ? (lp.lb.empty() ? -kInf : lp.lb[j]) : (lp.ub.empty() ? kInf : lp.ub[j]);
        if (std::isfinite(at)) {
            value = value + g * Q::from_double(at);
        } else {
            dual = aux_abs(g) <= eps * terms;
        }
    }
    check(dual, what + ": the multipliers are dual feasible");
    check(!dual || aux_abs(value - *ref.optimum) <= Q(100) * eps * size, what + ": no duality gap");
}

/// A random integer in [-k, k].
double aux_int(Rng &rng, int k) { return std::floor(rng.uniform(-k, k + 1.0)); }

/// A random program with integer data: most programs have degenerate vertices or repeated rows,
/// some no feasible point, some no optimum. A bound is absent, one-sided, a range or one value.
LinProg aux_integer_program(Rng &rng, int n, int m, int p) {
    LinProg lp;
    lp.n = n;
    for (int j = 0; j < n; ++j) {
        lp.f.push_back(aux_int(rng, 2));
    }
    for (int i = 0; i < m; ++i) {
        // a row again, twice the last one, or a new one
        const bool again = i > 0 && rng.uniform(0.0, 1.0) < 0.15;
        for (int j = 0; j < n; ++j) {
            lp.Aineq.push_back(again ? 2.0 * lp.Aineq[lp.Aineq.size() - std::size_t(n)]
                                     : aux_int(rng, 2));
        }
        lp.bineq.push_back(again ? 2.0 * lp.bineq.back() : aux_int(rng, 3));
    }
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j < n; ++j) {
            lp.Aeq.push_back(aux_int(rng, 2));
        }
        lp.beq.push_back(aux_int(rng, 2));
    }
    // the bounds of each variable; all absent in one program of four
    if (rng.uniform(0.0, 1.0) < 0.75) {
        for (int j = 0; j < n; ++j) {
            const double kind = aux_int(rng, 2), lo = aux_int(rng, 2);
            lp.lb.push_back(kind == -2 ? -kInf : lo);
            lp.ub.push_back(kind == -1 ? kInf : (kind == 0 ? lo : lo + 2.0));
        }
    }
    return lp;
}

/// The program with row i multiplied by row(i) and variable j replaced by col(j) y_j (powers of
/// two: the data stay exact), which has the same status and optimum.
template <class Scale>
LinProg aux_scaled(const LinProg &lp, const Scale &row, const Scale &col) {
    LinProg s = lp;
    const std::size_t n = std::size_t(lp.n);
    std::vector<double> c;
    for (std::size_t j = 0; j < n; ++j) {
        c.push_back(col());
        s.f[j] *= c[j];
        if (!s.lb.empty()) {
            s.lb[j] /= c[j];
            s.ub[j] /= c[j];
        }
    }
    const auto scale = [&](std::vector<double> &A, std::vector<double> &b) {
        for (std::size_t i = 0; i < b.size(); ++i) {
            const double r = row();
            b[i] *= r;
            for (std::size_t j = 0; j < n; ++j) {
                A[i * n + j] *= r * c[j];
            }
        }
    };
    scale(s.Aineq, s.bineq);
    scale(s.Aeq, s.beq);
    return s;
}

/// Random integer programs against the reference, and each with rows and variables scaled mildly.
void rational_reference() {
    Rng rng(4);
    int infeasible = 0, unbounded = 0, optimal = 0;
    for (int draw = 0; draw < 400; ++draw) {
        const int n = 1 + draw % 3, m = (draw / 3) % 6, p = draw % 4 == 0 ? 1 + draw % 2 : 0;
        const LinProg lp = aux_integer_program(rng, n, m, p);
        const Reference ref = aux_reference(lp);
        (!ref.feasible ? infeasible : ref.optimum ? optimal : unbounded) += 1;
        const std::string what = "integer program " + std::to_string(draw);
        aux_compare(lp, ref, what, 1e-9);
        const auto mild = [&] { return std::ldexp(1.0, int(aux_int(rng, 4))); };
        aux_compare(aux_scaled(lp, mild, mild), ref, what + " scaled", 1e-7);
    }
    std::cout << "integer programs: " << optimal << " optimal, " << infeasible << " infeasible, "
              << unbounded << " unbounded\n";
    check(optimal > 50 && infeasible > 50 && unbounded > 50, "programs of every status");
}

/// Programs without rows, with zero rows, and with one variable.
void empty_and_one_variable_programs() {
    // no rows: the bounds alone decide
    for (const double f : {-1.0, 0.0, 1.0}) {
        for (const double lo : {-kInf, -2.0, 3.0}) {
            for (const double hi : {3.0, kInf}) {
                LinProg lp;
                lp.n = 1;
                lp.f = {f};
                lp.lb = {lo};
                lp.ub = {hi};
                aux_compare(lp, aux_reference(lp),
                            "one variable, f = " + std::to_string(f) + " in [" +
                                std::to_string(lo) + ", " + std::to_string(hi) + "]",
                            1e-12);
            }
        }
    }
    // a zero row 0 <= r or 0 = r holds or makes the program infeasible
    for (const double r : {-1.0, 0.0, 1.0}) {
        for (const bool equality : {false, true}) {
            LinProg lp;
            lp.n = 2;
            lp.f = {1.0, 1.0};
            lp.lb = {0.0, 0.0};
            (equality ? lp.Aeq : lp.Aineq) = {0.0, 0.0};
            (equality ? lp.beq : lp.bineq) = {r};
            aux_compare(lp, aux_reference(lp), "a zero row with " + std::to_string(r), 1e-12);
        }
    }
    // no costs, no results
    LinProg lp;
    lp.n = 1;
    check(linprog(lp, std::vector<std::vector<double>>{}).empty(), "no cost, no result");
}

/// Beale's and Klee-Minty's programs: cycling and long paths of the simplex method.
void hard_paths() {
    // Beale's program cycles under the largest-coefficient rule: optimum -1/20
    LinProg beale;
    beale.n = 4;
    beale.f = {-0.75, 150.0, -0.02, 6.0};
    beale.Aineq = {0.25, -60.0, -0.04, 9.0, 0.5, -90.0, -0.02, 3.0, 0.0, 0.0, 1.0, 0.0};
    beale.bineq = {0.0, 0.0, 1.0};
    beale.lb = {0.0, 0.0, 0.0, 0.0};
    const LinProgResult b = linprog(beale);
    check(b.status == Status::optimal && test::close(b.fval, -0.05, 1e-9), "Beale's program");
    // Klee-Minty: max sum 2^(n-j) x_j, optimum 5^n
    for (int n = 2; n <= 8; ++n) {
        LinProg lp;
        lp.n = n;
        for (int i = 0; i < n; ++i) {
            lp.f.push_back(-std::ldexp(1.0, n - 1 - i));
            for (int j = 0; j < n; ++j) {
                lp.Aineq.push_back(j < i ? std::ldexp(1.0, i - j + 1) : (j == i ? 1.0 : 0.0));
            }
            lp.bineq.push_back(std::pow(5.0, i + 1));
        }
        lp.lb.assign(std::size_t(n), 0.0);
        const LinProgResult r = linprog(lp);
        check(r.status == Status::optimal && test::close(r.fval, -std::pow(5.0, n), 1e-3),
              "Klee-Minty " + std::to_string(n));
    }
}

/// Tiny and huge coefficients: the solver may answer wrong (its tolerances are absolute), or give
/// up, but the check of its answer never contradicts the reference.
void extreme_coefficients() {
    // the certificates are the subject: the check is on, whatever the backend
    const LinProgCheckScope on("on");
    Rng rng(4);
    int wrong = 0, total = 0;
    for (int draw = 0; draw < 240; ++draw) {
        const int n = 1 + draw % 3, m = 1 + (draw / 3) % 4, p = draw % 4 == 0 ? 1 : 0;
        const int size = draw % 3 == 0 ? 20 : (draw % 3 == 1 ? 60 : 200);
        const auto scale = [&] { return std::ldexp(1.0, int(aux_int(rng, size))); };
        const LinProg lp = aux_scaled(aux_integer_program(rng, n, m, p), scale, scale);
        const Reference ref = aux_reference(lp);
        const std::string what = "extreme program " + std::to_string(draw);
        // the solver ends, with an answer or the error of its pivot limit
        LinProgResult q;
        try {
            q = linprog(lp);
        } catch (const Error &) {
            ++wrong;
            continue;
        }
        const Status expected = !ref.feasible ? Status::infeasible
                                : ref.optimum ? Status::optimal
                                              : Status::unbounded;
        // the solver's status is counted, the certificates are checked
        ++total;
        wrong += q.status != expected ? 1 : 0;
        check(!q.empty || !ref.feasible, what + ": certified empty only without a point");
        check(q.lower == -kInf || !ref.feasible ||
                  (ref.optimum && Q::from_double(q.lower) <= *ref.optimum),
              what + ": the certified lower bound holds");
        check(!q.feasible || ref.feasible, what + ": a certified point only of a feasible program");
        check(!std::isfinite(q.upper) ||
                  (ref.feasible && (!ref.optimum || *ref.optimum <= Q::from_double(q.upper))),
              what + ": the certified upper bound holds");
    }
    std::cout << "extreme coefficients: " << wrong << " of " << total
              << " answers of the solver have another status than the reference\n";
}

/// The rows scaled by powers of two: the same program, and a solution of a program with rows of the
/// sizes 1e-300 to 1e300, where the absolute tolerances of the solver fail.
void scaled_rows() {
    // max x + y with x + 2 y <= 4, 3 x + y <= 6 and x - y = 0.5, every row times its own size
    for (const double size : {1.0, 1e-12, 1e12, 1e-300, 1e300}) {
        LinProg lp;
        lp.n = 2;
        lp.f = {-1.0, -1.0};
        lp.Aineq = {1.0 * size, 2.0 * size, 3.0, 1.0};
        lp.bineq = {4.0 * size, 6.0};
        lp.Aeq = {1.0 * size, -1.0 * size};
        lp.beq = {0.5 * size};
        const LinProg scaled = linprog_scale_rows(lp);
        // one power of two for the coefficients and the right-hand side of a row, exactly
        const double k = scaled.Aineq[0] / lp.Aineq[0];
        int exponent = 0;
        check(std::frexp(k, &exponent) == 0.5 && scaled.Aineq[1] == k * lp.Aineq[1] &&
                  scaled.bineq[0] / k == lp.bineq[0],
              "scaled rows: a power of two");
        check(scaled.Aineq[1] >= 1.0 && scaled.Aineq[1] < 2.0, "scaled rows: of the size one");
        const LinProgResult r = linprog(scaled);
        check(r.status == Status::optimal && std::abs(r.x[0] - 1.625) < 1e-9 &&
                  std::abs(r.x[1] - 1.125) < 1e-9,
              "scaled rows: the optimum at the size " + std::to_string(std::log10(size)));
    }
    // a row whose values do not fit at the size one stays exact: scaled as far as it can be
    LinProg mixed;
    mixed.n = 2;
    mixed.f = {1.0, 1.0};
    mixed.Aeq = {1e-300, 0.0, 1e300, 1e-300, 0.0, 0.0};
    mixed.beq = {1e300, 1.0, 0.0};
    const LinProg out = linprog_scale_rows(mixed);
    bool exact = true;
    for (std::size_t i = 0; i < 2; ++i) {
        const double k = out.beq[i] / mixed.beq[i];
        exact = exact && std::isfinite(out.beq[i]) && out.beq[i] / k == mixed.beq[i];
        for (std::size_t j = 2 * i; j < 2 * i + 2; ++j) {
            exact = exact && out.Aeq[j] / k == mixed.Aeq[j];
        }
    }
    check(exact && out.Aeq[4] == 0.0 && out.beq[2] == 0.0, "scaled rows: exact at the limits");
}

/// Checked, a NaN or an infinity in any part of the data gives no bound, point or emptiness; the
/// same program without it is bounded. An infinite bound of a variable is no bound.
void data_not_finite() {
    LinProg box;
    box.n = 2;
    box.Aineq = {1.0, 1.0};
    box.bineq = {1.0};
    box.Aeq = {1.0, -1.0};
    box.beq = {0.0};
    box.lb = {0.0, 0.0};
    box.ub = {1.0, 1.0};
    const auto claims_nothing = [](const LinProgResult &q) {
        return q.lower == -kInf && q.upper == kInf && !q.feasible && !q.empty;
    };
    check(std::isfinite(linprog(box, {{1.0, 0.0}}, true).front().lower), "finite data: bounded");
    // every part of the data in turn, with NaN and both infinities
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const double bad : {nan, kInf, -kInf}) {
        for (std::vector<double> LinProg::*at :
             {&LinProg::Aineq, &LinProg::bineq, &LinProg::Aeq, &LinProg::beq}) {
            LinProg wrong = box;
            (wrong.*at)[0] = bad;
            check(claims_nothing(linprog(wrong, {{1.0, 0.0}}, true).front()), "a row not finite");
        }
        check(claims_nothing(linprog(box, {{bad, 0.0}}, true).front()), "a cost not finite");
        check(claims_nothing(linprog(box, {bad, 0.0}, {0.0}, {{1.0}}, true).front()),
              "G not finite");
        check(claims_nothing(linprog(box, {1.0, 0.0}, {bad}, {{1.0}}, true).front()),
              "c not finite");
    }
    for (std::vector<double> LinProg::*at : {&LinProg::lb, &LinProg::ub}) {
        LinProg wrong = box;
        (wrong.*at)[0] = nan;
        check(claims_nothing(linprog(wrong, {{1.0, 0.0}}, true).front()), "a NaN bound");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    known_programs();
    random_planar_programs();
    multipliers();
    shared_phase_one();
    no_variables();
    rational_reference();
    empty_and_one_variable_programs();
    hard_paths();
    extreme_coefficients();
    scaled_rows();
    data_not_finite();
    return test::finish("linprog");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
