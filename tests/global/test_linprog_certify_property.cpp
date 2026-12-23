// test_linprog_certify_property - the certified answers of linprog against the exact optimum
//
// Seeded random programs of 2 and 3 variables in a box, with inequality rows (some programs empty)
// and an equality: the exact optimum is the least cost over the vertices, every one found by an
// exact solve of n active constraints. Every lower bound is at most the optimum, every point meets
// all rows and bounds exactly and its upper bound is at least its cost, a program is proved empty
// only if it has no vertex, and nearly every nonempty program gets a lower bound within 1e-9.

// Authors:       Claude Opus 5.5
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/global/linprog_certify

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "global/exact_rational.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using cora::ExactRational;
using cora::LinProg;
using cora::LinProgResult;
using cora::Rng;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;
using Qs = std::vector<Q>;

/// A constraint a'x <= r (or = r) read exactly.
struct Row {
    Qs a;
    Q r;
};

/// The solution of the square system rows x = r, none if it is singular.
std::optional<Qs> aux_solve(std::vector<Row> rows) {
    const std::size_t n = rows.size();
    for (std::size_t c = 0; c < n; ++c) {
        std::size_t p = c;
        while (p < n && rows[p].a[c].is_zero()) {
            ++p;
        }
        if (p == n) {
            return std::nullopt;
        }
        std::swap(rows[c], rows[p]);
        // the column cleared below and above the pivot
        for (std::size_t i = 0; i < n; ++i) {
            if (i == c || rows[i].a[c].is_zero()) {
                continue;
            }
            const Q f = rows[i].a[c] / rows[c].a[c];
            for (std::size_t k = 0; k < n; ++k) {
                rows[i].a[k] = rows[i].a[k] - f * rows[c].a[k];
            }
            rows[i].r = rows[i].r - f * rows[c].r;
        }
    }
    Qs x(n);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = rows[i].r / rows[i].a[i];
    }
    return x;
}

/// a'x exactly.
Q aux_dot(const Qs &a, const Qs &x) {
    Q s;
    for (std::size_t j = 0; j < a.size(); ++j) {
        s = s + a[j] * x[j];
    }
    return s;
}

/// The doubles read exactly.
Qs aux_exact(const std::vector<double> &v) {
    Qs out;
    for (const double x : v) {
        out.push_back(Q::from_double(x));
    }
    return out;
}

/// The program's inequalities (rows and finite bounds) and equalities, exactly.
std::pair<std::vector<Row>, std::vector<Row>> aux_constraints(const LinProg &lp) {
    const std::size_t n = std::size_t(lp.n);
    std::vector<Row> ineq, eq;
    for (std::size_t i = 0; i < lp.bineq.size(); ++i) {
        const std::vector<double> a(lp.Aineq.begin() + std::ptrdiff_t(i * n),
                                    lp.Aineq.begin() + std::ptrdiff_t((i + 1) * n));
        ineq.push_back({aux_exact(a), Q::from_double(lp.bineq[i])});
    }
    for (std::size_t j = 0; j < n; ++j) {
        Qs e(n);
        e[j] = Q(1);
        ineq.push_back({e, Q::from_double(lp.ub[j])});
        e[j] = Q(-1);
        ineq.push_back({e, -Q::from_double(lp.lb[j])});
    }
    for (std::size_t i = 0; i < lp.beq.size(); ++i) {
        const std::vector<double> a(lp.Aeq.begin() + std::ptrdiff_t(i * n),
                                    lp.Aeq.begin() + std::ptrdiff_t((i + 1) * n));
        eq.push_back({aux_exact(a), Q::from_double(lp.beq[i])});
    }
    return {ineq, eq};
}

/// Whether x meets every constraint exactly.
bool aux_feasible(const std::vector<Row> &ineq, const std::vector<Row> &eq, const Qs &x) {
    for (const Row &c : ineq) {
        if (!(aux_dot(c.a, x) <= c.r)) {
            return false;
        }
    }
    for (const Row &c : eq) {
        if (aux_dot(c.a, x) != c.r) {
            return false;
        }
    }
    return true;
}

/// The vertices of the bounded program: every choice of active inequalities with the equalities.
std::vector<Qs> aux_vertices(const LinProg &lp) {
    const auto [ineq, eq] = aux_constraints(lp);
    const std::size_t n = std::size_t(lp.n), m = ineq.size();
    std::vector<Qs> out;
    // the subsets of k of the m inequalities, as bit masks
    for (std::size_t mask = 0; mask < (std::size_t(1) << m); ++mask) {
        std::vector<Row> active = eq;
        for (std::size_t i = 0; i < m; ++i) {
            if ((mask >> i) & 1U) {
                active.push_back(ineq[i]);
            }
        }
        if (active.size() != n) {
            continue;
        }
        const std::optional<Qs> x = aux_solve(active);
        if (x && aux_feasible(ineq, eq, *x)) {
            out.push_back(*x);
        }
    }
    return out;
}

/// A random program of n variables in the box [-2, 2]^n: m rows around a random point (empty for
/// some draws) and p equalities through it.
LinProg aux_program(Rng &rng, int n, int m, int p) {
    LinProg lp;
    lp.n = n;
    std::vector<double> c(static_cast<std::size_t>(n));
    for (double &x : c) {
        x = rng.uniform(-1.0, 1.0);
    }
    for (int i = 0; i < m + p; ++i) {
        double value = 0.0;
        std::vector<double> &A = i < m ? lp.Aineq : lp.Aeq;
        for (int j = 0; j < n; ++j) {
            const double a = rng.uniform(-1.0, 1.0);
            A.push_back(a);
            value += a * c[std::size_t(j)];
        }
        if (i < m) {
            lp.bineq.push_back(value + rng.uniform(-0.4, 1.0));
        } else {
            lp.beq.push_back(value);
        }
    }
    lp.lb.assign(std::size_t(n), -2.0);
    lp.ub.assign(std::size_t(n), 2.0);
    return lp;
}

/// Tallies of the draws.
struct Counts {
    int nonempty = 0, tight = 0, empty = 0, proved_empty = 0;
};

/// The certificates of one program against its exact optimum.
void aux_check(const LinProg &lp, const std::vector<std::vector<double>> &costs, Counts &counts,
               const std::string &what) {
    const std::vector<LinProgResult> qs = cora::linprog(lp, costs);
    const std::vector<Qs> vertices = aux_vertices(lp);
    const auto [ineq, eq] = aux_constraints(lp);
    for (std::size_t k = 0; k < costs.size(); ++k) {
        const LinProgResult &q = qs[k];
        const Qs c = aux_exact(costs[k]);
        // the exact optimum over the vertices
        std::optional<Q> opt;
        for (const Qs &v : vertices) {
            const Q value = aux_dot(c, v);
            opt = !opt || value < *opt ? value : *opt;
        }
        check(!q.empty || vertices.empty(), what + ": empty only without a point");
        counts.empty += vertices.empty() ? 1 : 0;
        counts.proved_empty += q.empty ? 1 : 0;
        if (q.feasible) {
            const Qs x = aux_exact(q.x);
            check(aux_feasible(ineq, eq, x), what + ": the point meets every constraint exactly");
            check(std::isfinite(q.upper) && aux_dot(c, x) <= Q::from_double(q.upper),
                  what + ": the upper bound is at least the cost of the point");
        }
        if (!opt) {
            continue;
        }
        ++counts.nonempty;
        if (std::isfinite(q.lower)) {
            check(Q::from_double(q.lower) <= *opt,
                  what + ": the lower bound is at most the optimum");
            const Q gap = *opt - Q::from_double(q.lower);
            counts.tight += gap <= Q::from_double(1e-9) ? 1 : 0;
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // the answers are checked (off the lean backend they are not by default)
    const cora::LinProgCheckScope on("on");
    Rng rng(21);
    Counts counts;
    for (int draw = 0; draw < 60; ++draw) {
        const int n = 2 + draw % 2, m = 2 + draw % 4, p = draw % 3 == 0 ? 1 : 0;
        const LinProg lp = aux_program(rng, n, m, p);
        std::vector<std::vector<double>> costs;
        for (int k = 0; k < 3; ++k) {
            std::vector<double> f(static_cast<std::size_t>(n));
            for (double &x : f) {
                x = rng.uniform(-1.0, 1.0);
            }
            costs.push_back(f);
        }
        costs.emplace_back(); // no cost: feasibility
        aux_check(lp, costs, counts, "draw " + std::to_string(draw));
    }
    // tight bounds and emptiness proofs for nearly every draw
    check(counts.nonempty > 100 && counts.tight >= counts.nonempty * 9 / 10,
          "a tight lower bound for nearly every program with a point");
    check(counts.empty > 0 && counts.proved_empty >= counts.empty * 9 / 10,
          "emptiness proved for nearly every program without a point");
    return test::finish("linprog certify property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
