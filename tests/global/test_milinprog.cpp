// test_milinprog - mixed-integer programs: enumeration, knapsack, assignment, big-M rows, limits
//
// Random programs with binary and general integers, continuous variables, equalities, repeated
// rows (degenerate), infeasible and unbounded ones are compared with the enumeration of every
// integer assignment (a linear program for the rest). Knapsacks have their optimum by dynamic
// programming, assignments by the enumeration of the permutations, the big-M programs by the
// enumeration of the choices. Every returned point is checked against the program.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/global/milinprog

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/milinprog.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using namespace cora;
using test::check;
using Status = MiLinProgResult::Status;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();

/// Whether x meets the bounds, the integrality and the rows of p.
bool is_point(const MiLinProg &p, const std::vector<double> &x) {
    const LinProg &lp = p.lp;
    const std::size_t n = std::size_t(lp.n);
    bool ok = x.size() == n;
    for (std::size_t j = 0; ok && j < n; ++j) {
        ok = (lp.lb.empty() || x[j] >= lp.lb[j]) && (lp.ub.empty() || x[j] <= lp.ub[j]);
    }
    for (const int j : p.intcon) {
        ok = ok && x[std::size_t(j)] == std::round(x[std::size_t(j)]);
    }
    for (std::size_t i = 0; ok && i < lp.bineq.size(); ++i) {
        const double a = std::inner_product(x.begin(), x.end(), &lp.Aineq[i * n], 0.0);
        ok = a <= lp.bineq[i] + 1e-6;
    }
    for (std::size_t i = 0; ok && i < lp.beq.size(); ++i) {
        const double a = std::inner_product(x.begin(), x.end(), &lp.Aeq[i * n], 0.0);
        ok = std::abs(a - lp.beq[i]) <= 1e-6;
    }
    return ok;
}

/// The least value by enumeration of the integer assignments: +Inf if there is no point, -Inf if
/// one assignment is unbounded. Every integer variable has finite bounds.
double enumerate(const MiLinProg &p) {
    std::vector<double> x;
    x.reserve(p.intcon.size());
    for (const int j : p.intcon) {
        x.push_back(p.lp.lb[std::size_t(j)]);
    }
    // each assignment of the integers, counted like an odometer
    double best = kInf;
    while (true) {
        LinProg lp = p.lp;
        for (std::size_t i = 0; i < p.intcon.size(); ++i) {
            lp.lb[std::size_t(p.intcon[i])] = lp.ub[std::size_t(p.intcon[i])] = x[i];
        }
        const LinProgResult r = linprog(lp, false);
        if (r.status == LinProgResult::Status::unbounded) {
            return -kInf;
        }
        if (r.status == LinProgResult::Status::optimal) {
            best = std::min(best, r.fval);
        }
        std::size_t i = 0;
        for (; i < x.size(); ++i) {
            if (++x[i] <= p.lp.ub[std::size_t(p.intcon[i])]) {
                break;
            }
            x[i] = p.lp.lb[std::size_t(p.intcon[i])];
        }
        if (i == x.size()) {
            return best;
        }
    }
}

/// An integer of [lo, hi].
int draw(Rng &rng, int lo, int hi) {
    return lo + int(rng.uniform(1, 0.0, 1.0)[0] * (hi - lo + 1)) % (hi - lo + 1);
}

/// A random program: integer data, binaries and general integers, then continuous variables.
MiLinProg random_program(Rng &rng, bool free_continuous) {
    MiLinProg p;
    const int bin = draw(rng, 0, 5), gen = draw(rng, bin == 0 ? 1 : 0, 3), con = draw(rng, 0, 3);
    LinProg &lp = p.lp;
    lp.n = bin + gen + con;
    for (int j = 0; j < lp.n; ++j) {
        const bool integer = j < bin + gen;
        lp.f.push_back(draw(rng, -5, 5));
        lp.lb.push_back(j < bin ? 0 : draw(rng, -3, 0));
        lp.ub.push_back(j < bin ? 1 : lp.lb.back() + draw(rng, 0, 4));
        if (integer) {
            p.intcon.push_back(j);
        } else if (free_continuous && draw(rng, 0, 1) == 1) {
            lp.lb.back() = -kInf;
            if (draw(rng, 0, 1) == 1) {
                lp.ub.back() = kInf;
            }
        }
    }
    // random rows
    const int mi = draw(rng, 0, 6), me = draw(rng, 0, 4) == 0 ? draw(rng, 1, 2) : 0;
    for (int i = 0; i < mi; ++i) {
        for (int j = 0; j < lp.n; ++j) {
            lp.Aineq.push_back(draw(rng, 0, 2) == 0 ? 0 : draw(rng, -4, 4));
        }
        lp.bineq.push_back(draw(rng, -6, 8));
    }
    for (int i = 0; i < me; ++i) {
        for (int j = 0; j < lp.n; ++j) {
            lp.Aeq.push_back(draw(rng, 0, 1) == 0 ? 0 : draw(rng, -2, 2));
        }
        lp.beq.push_back(draw(rng, -3, 3));
    }
    // a repeated row and a sum of two make vertices degenerate
    if (mi >= 2 && draw(rng, 0, 2) == 0) {
        for (int j = 0; j < lp.n; ++j) {
            const double v =
                lp.Aineq[std::size_t(j)] + lp.Aineq[std::size_t(lp.n) + std::size_t(j)];
            lp.Aineq.push_back(v);
        }
        lp.bineq.push_back(lp.bineq[0] + lp.bineq[1]);
    }
    return p;
}

/// Solves p and compares with the reference value (+Inf: infeasible, -Inf: unbounded).
void compare(const MiLinProg &p, double expected, const MiLinProgOptions &o,
             const std::string &what) {
    const MiLinProgResult r = milinprog(p, o);
    // the status first, then the value and the point
    if (expected == kInf) {
        check(r.status == Status::infeasible, what + ": infeasible, got " + to_string(r.status));
    } else if (expected == -kInf) {
        check(r.status == Status::unbounded && is_point(p, r.x),
              what + ": unbounded, got " + to_string(r.status));
    } else {
        const bool right = r.status == Status::optimal && test::close(r.fval, expected, 1e-5) &&
                           r.bound <= expected + 1e-5 && is_point(p, r.x);
        // compare status, value and point
        check(right, what + ": optimum " + std::to_string(expected) + ", got " +
                         std::to_string(r.fval) + " " + to_string(r.status));
    }
}

void random_programs() {
    // the first 450 have bounded variables, the others free continuous ones
    Rng rng(7);
    int infeasible = 0, unbounded = 0;
    int64_t nodes = 0, programs = 0;
    for (int k = 0; k < 600; ++k) {
        const MiLinProg p = random_program(rng, k >= 450);
        const double expected = enumerate(p);
        infeasible += expected == kInf;
        unbounded += expected == -kInf;
        MiLinProgOptions o;
        o.branching = k % 3 == 1 ? "most_fractional" : "pseudo_cost";
        o.heuristic = k % 5 != 2;
        // the same answer whatever the rule and heuristic
        compare(p, expected, o, "random " + std::to_string(k));
        // the statistics of the search
        const MiLinProgResult r = milinprog(p, o);
        nodes += r.nodes;
        programs += r.programs;
    }
    // each status occurs often enough to be tested
    check(infeasible > 30 && unbounded > 5, "the random programs cover the statuses");
    std::cout << "random: 600 programs, " << infeasible << " infeasible, " << unbounded
              << " unbounded, " << nodes << " nodes, " << programs << " linear programs\n";
}

void knapsacks() {
    Rng rng(11);
    for (int k = 0; k < 20; ++k) {
        const int n = draw(rng, 10, 30), capacity = draw(rng, 40, 120);
        MiLinProg p;
        p.lp.n = n;
        // the best value of each capacity by dynamic programming
        std::vector<double> best(std::size_t(capacity) + 1, 0.0);
        for (int j = 0; j < n; ++j) {
            const int weight = draw(rng, 3, 30), value = weight + draw(rng, 0, 6);
            p.lp.f.push_back(-value);
            p.lp.Aineq.push_back(weight);
            p.intcon.push_back(j);
            for (int c = capacity; c >= weight; --c) {
                best[std::size_t(c)] =
                    std::max(best[std::size_t(c)], best[std::size_t(c - weight)] + value);
            }
        }
        // one capacity row over binary variables
        p.lp.bineq = {double(capacity)};
        p.lp.lb.assign(std::size_t(n), 0.0);
        p.lp.ub.assign(std::size_t(n), 1.0);
        compare(p, -best.back(), {}, "knapsack " + std::to_string(k));
    }
}

void assignments() {
    Rng rng(13);
    for (int k = 0; k < 15; ++k) {
        const int m = draw(rng, 3, 6);
        MiLinProg p;
        p.lp.n = m * m;
        std::vector<double> c;
        for (int j = 0; j < m * m; ++j) {
            c.push_back(draw(rng, 0, 20));
            p.intcon.push_back(j);
        }
        p.lp.f = c;
        p.lp.lb.assign(std::size_t(m) * m, 0.0);
        p.lp.ub.assign(std::size_t(m) * m, 1.0);
        // each row and each column is chosen once
        for (int side = 0; side < 2; ++side) {
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < m * m; ++j) {
                    p.lp.Aeq.push_back((side == 0 ? j / m : j % m) == i);
                }
                p.lp.beq.push_back(1);
            }
        }
        // the best of all permutations
        std::vector<int> perm(static_cast<std::size_t>(m));
        std::iota(perm.begin(), perm.end(), 0);
        double best = kInf;
        do {
            double v = 0;
            for (int i = 0; i < m; ++i) {
                v += c[std::size_t(i) * m + std::size_t(perm[std::size_t(i)])];
            }
            best = std::min(best, v);
        } while (std::next_permutation(perm.begin(), perm.end()));
        compare(p, best, {}, "assignment " + std::to_string(k));
    }
}

/// min x'c over the plane points in one of several boxes, the choice by binaries with big-M rows.
void big_m() {
    Rng rng(17);
    for (const double M : {1e3, 1e4, 1e5}) {
        for (int k = 0; k < 15; ++k) {
            const int boxes = draw(rng, 2, 5);
            MiLinProg p;
            p.lp.n = 2 + boxes;
            const double c0 = draw(rng, -3, 3), c1 = draw(rng, -3, 3);
            p.lp.f = {c0, c1};
            p.lp.f.resize(std::size_t(p.lp.n), 0.0);
            p.lp.lb = {-50, -50};
            p.lp.ub = {50, 50};
            double best = kInf;
            // a row per side of each box, lifted by M unless it is chosen
            for (int b = 0; b < boxes; ++b) {
                const double x = draw(rng, -20, 20) + 0.5, y = draw(rng, -20, 20);
                const double w = draw(rng, 1, 5);
                for (const auto &[a0, a1, rhs] : {std::array<double, 3>{1, 0, x + w},
                                                  {-1, 0, w - x},
                                                  {0, 1, y + w},
                                                  {0, -1, w - y}}) {
                    std::vector<double> row(std::size_t(p.lp.n), 0.0);
                    // one box after the other
                    row[0] = a0;
                    row[1] = a1;
                    row[2 + std::size_t(b)] = M;
                    p.lp.Aineq.insert(p.lp.Aineq.end(), row.begin(), row.end());
                    p.lp.bineq.push_back(rhs + M);
                }
                best =
                    std::min(best, c0 * (c0 > 0 ? x - w : x + w) + c1 * (c1 > 0 ? y - w : y + w));
                p.intcon.push_back(2 + b);
                p.lp.lb.push_back(0);
                p.lp.ub.push_back(1);
            }
            std::vector<double> sum(std::size_t(p.lp.n), 1.0);
            sum[0] = sum[1] = 0.0;
            p.lp.Aeq = sum;
            p.lp.beq = {1};
            compare(p, best, {}, "big-M " + std::to_string(int(M)) + " " + std::to_string(k));
        }
    }
}

void limits_and_errors() {
    // a knapsack that needs a search
    MiLinProg p;
    p.lp.n = 6;
    p.lp.f = {-92, -57, -49, -68, -60, -43};
    p.lp.Aineq = {23, 31, 29, 44, 53, 38};
    p.lp.bineq = {100};
    p.lp.lb.assign(6, 0.0);
    p.lp.ub.assign(6, 1.0);
    p.intcon = {0, 1, 2, 3, 4, 5};
    MiLinProgOptions o;
    o.max_nodes = 0;
    MiLinProgResult r = milinprog(p, o);
    check(r.status == Status::no_answer && r.x.empty() && r.nodes == 0, "no node, no answer");
    o.max_nodes = 1;
    r = milinprog(p, o);
    check(r.status == Status::feasible && is_point(p, r.x) && r.bound <= r.fval && r.nodes == 1,
          "one node: a point of the heuristic with its bound");
    o = {};
    o.max_time = 0;
    check(milinprog(p, o).status != Status::infeasible, "no time is not infeasible");
    // a wide gap accepts an early point
    o = {};
    o.gap_rel = 0.5;
    r = milinprog(p, o);
    check(r.status == Status::optimal && is_point(p, r.x), "a wide gap");
    // no integers: the linear program; unbounded and infeasible integers
    MiLinProg q;
    q.lp.n = 1;
    q.lp.f = {-1};
    check(milinprog(q).status == Status::unbounded, "an unbounded linear program");
    q.intcon = {0};
    check(milinprog(q).status == Status::unbounded, "an unbounded integer");
    q.lp.lb = {0.2};
    q.lp.ub = {0.8};
    check(milinprog(q).status == Status::infeasible, "no integer between the bounds");
    q.lp.f = {0};
    q.lp.lb = {0};
    // an equation that no integer solves
    q.lp.ub = {};
    q.lp.Aeq = {2};
    q.lp.beq = {3};
    check(milinprog(q).status == Status::infeasible, "2 x = 3 has no integer");

    q.intcon = {1};
    check(test::raises([&] { milinprog(q); }, Error::wrong_value), "an index outside");
    q.intcon = {};
    q.lp.beq = {kInf};
    check(test::raises([&] { milinprog(q); }, Error::wrong_value), "data that is not finite");
    q.lp.beq = {1, 2};
    check(test::raises([&] { milinprog(q); }, Error::dimension_mismatch), "rows and sides");
    q.lp.beq = {1};
    o = {};
    o.branching = "strong";
    check(test::raises([&] { milinprog(q, o); }, Error::wrong_value), "an unknown rule");
    o = {};
    o.row_tol = -1;
    check(test::raises([&] { milinprog(q, o); }, Error::wrong_value), "a negative tolerance");
    const ChecksScope off(false);
    check(milinprog(q).status == Status::optimal, "with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    limits_and_errors();
    random_programs();
    knapsacks();
    assignments();
    big_m();
    return test::finish("milinprog");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
