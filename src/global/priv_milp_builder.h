// priv_milp_builder - a mixed-integer program written row by row
//
// Variables are added as they are needed and rows hold their nonzero terms only; the encodings of
// formulas, automata and sets share it, and the dense program is made once at the end. The
// minimum and maximum of affine expressions are the big-M encodings of [1].
//
// Syntax:
//           detail::MilpBuilder B;
//           int x = B.add(lo, hi);
//           int z = B.binary();
//           B.row(terms, rhs);
//           B.equal(terms, rhs);
//           int r = B.extreme(expressions, maximum, M);
//           MiLinProg problem = B.program();
//
// See also: milinprog
//
// References:
//    [1] V. Raman et al., "Model predictive control with signal temporal logic specifications",
//        CDC 2014

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA pads dense matrices in each encoding

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/global/milinprog.h"

#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace cora::detail {

/// The nonzero terms (variable, coefficient) of a row.
using MilpTerms = std::vector<std::pair<int, double>>;

/// The affine expression terms'x + constant.
struct MilpAffine {
    MilpTerms terms;
    double constant = 0;
};

/// A mixed-integer program under construction.
struct MilpBuilder {
    struct Row {
        MilpTerms a;
        double b = 0;
    };
    std::vector<double> lb, ub;
    std::vector<int> intcon;
    std::vector<Row> ineq, eq;
    double max_time = std::numeric_limits<double>::infinity(); ///< the seconds of one search

    /// The builder that holds a given program, its cost left out.
    static MilpBuilder from(const MiLinProg &p) {
        MilpBuilder B{p.lp.lb, p.lp.ub, p.intcon, {}, {}};
        B.lb.resize(std::size_t(p.lp.n), -std::numeric_limits<double>::infinity());
        B.ub.resize(std::size_t(p.lp.n), std::numeric_limits<double>::infinity());
        const auto sparse = [n = std::size_t(p.lp.n)](const std::vector<double> &A,
                                                      const std::vector<double> &b,
                                                      std::vector<Row> &rows) {
            for (std::size_t i = 0; i < b.size(); ++i) {
                Row row{{}, b[i]};
                for (std::size_t j = 0; j < n; ++j) {
                    if (A[i * n + j] != 0) {
                        row.a.emplace_back(int(j), A[i * n + j]);
                    }
                }
                rows.push_back(std::move(row));
            }
        };
        sparse(p.lp.Aineq, p.lp.bineq, B.ineq);
        sparse(p.lp.Aeq, p.lp.beq, B.eq);
        return B;
    }

    /// A new continuous variable with the bounds lo, hi.
    int add(double lo = -std::numeric_limits<double>::infinity(),
            double hi = std::numeric_limits<double>::infinity()) {
        lb.push_back(lo);
        ub.push_back(hi);
        return int(lb.size()) - 1;
    }

    /// A new variable in {0, 1}.
    int binary() {
        intcon.push_back(add(0.0, 1.0));
        return intcon.back();
    }

    /// The row a'x <= b.
    void row(MilpTerms a, double b) { ineq.push_back({std::move(a), b}); }

    /// The row a'x = b.
    void equal(MilpTerms a, double b) { eq.push_back({std::move(a), b}); }

    /// A new variable equal to the largest (maximum) or least of the expressions, their spread
    /// below M: r >= e_i, r <= e_i + M (1 - z_i), sum z = 1, mirrored for the least.
    int extreme(const std::vector<MilpAffine> &e, bool maximum, double M) {
        const int r = add();
        const double s = maximum ? 1.0 : -1.0;
        MilpTerms chosen;
        for (const MilpAffine &f : e) {
            const int z = binary();
            chosen.emplace_back(z, 1.0);
            MilpTerms bound{{r, -s}}, attained{{r, s}, {z, M}};
            for (const auto &[j, a] : f.terms) {
                bound.emplace_back(j, s * a);
                attained.emplace_back(j, -s * a);
            }
            row(std::move(bound), -s * f.constant);
            row(std::move(attained), M + s * f.constant);
        }
        equal(std::move(chosen), 1.0);
        return r;
    }

    /// The dense program; its cost is zero.
    MiLinProg program() const {
        MiLinProg out;
        out.intcon = intcon;
        out.lp.n = int(lb.size());
        out.lp.f.assign(lb.size(), 0.0);
        out.lp.lb = lb;
        out.lp.ub = ub;
        const auto dense = [n = lb.size()](const std::vector<Row> &rows, std::vector<double> &A,
                                           std::vector<double> &b) {
            A.assign(rows.size() * n, 0.0);
            for (std::size_t i = 0; i < rows.size(); ++i) {
                for (const auto &[j, v] : rows[i].a) {
                    A[i * n + std::size_t(j)] += v;
                }
                b.push_back(rows[i].b);
            }
        };
        dense(ineq, out.lp.Aineq, out.lp.bineq);
        dense(eq, out.lp.Aeq, out.lp.beq);
        return out;
    }
};

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
