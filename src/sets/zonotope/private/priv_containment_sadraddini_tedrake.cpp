// priv_containment_sadraddini_tedrake - zonotope in zonotope, sufficient test, by a linear program
//
// The inner zonotope (c_in, G_in) lies in the outer one if G_in = G_out Gamma and
// c_in - c_out = G_out beta with |[Gamma beta]|_inf (the largest absolute row sum) at most 1
// (Sadraddini and Tedrake, CDC 2019, Thm. 3). The program minimizes that row sum; its rows are
// scaled by powers of two for the absolute tolerances of the solver. With a slack s the inner set
// may also leave the scaled outer one by up to s_i in coordinate i: G_in = G_out [Gamma beta] + D,
// sum_j |D_ij| <= s_i. Box generators of radius s would say the same, but a program with tiny
// generators is ill-conditioned.
//
// The dual program ("approx:stDual") has the same optimum by duality: this one decides both.
//
// Syntax:
//           double scaling = priv_containment_sadraddini_tedrake(inner, outer);
//           double scaling = priv_containment_sadraddini_tedrake(inner, outer, slack);
//
// Inputs:
//           inner - the zonotope that is to lie in outer
//           outer - a zonotope
//           slack - how far inner may leave outer per coordinate (n); optional, default: none
//
// Outputs:
//           scaling - the least row sum; up to 1 the solver finds inner in outer, infinity if none
//
// See also: priv_containment_vertex_enumeration
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.
//    [2] A. Kulmburg, L. Schaefer, M. Althoff. "Approximability of the containment problem for
//        zonotopes and ellipsotopes", IEEE TAC, 2025.

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_SadraddiniTedrake.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_SadraddiniTedrakeDual.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "sets/zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The inner generators and the offset of the centers as one matrix (n x (m + 1), row-major).
std::vector<double> aux_inner_matrix(const HostZonotope &inner, const HostZonotope &outer) {
    const int64_t n = inner.n, mi = inner.m + 1;
    std::vector<double> Gin(std::size_t(n * mi));
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j + 1 < mi; ++j) {
            Gin[i * mi + j] = inner.G[i * inner.m + j];
        }
        Gin[i * mi + mi - 1] = inner.c[i] - outer.c[i];
    }
    return Gin;
}

/// The program with the variables Gamma (mc x mi, column by column), Lambda (the same), the slack
/// D (n x mi) and its absolute values, and tau, minimizing tau.
LinProg aux_program(int64_t block, int64_t slack) {
    LinProg lp;
    lp.n = int(2 * block + 2 * slack + 1);
    lp.f.assign(lp.n, 0.0);
    lp.f.back() = 1.0;
    return lp;
}

/// The equalities G_out Gamma + D = G_in, column by column.
void aux_add_equalities(LinProg &lp, const HostZonotope &outer, const std::vector<double> &Gin,
                        int64_t n, int64_t mi, bool slack) {
    const int64_t mc = outer.m;
    for (int64_t j = 0; j < mi; ++j) {
        for (int64_t i = 0; i < n; ++i) {
            std::vector<double> row(lp.n, 0.0);
            for (int64_t k = 0; k < mc; ++k) {
                row[j * mc + k] = outer.G[i * mc + k];
            }
            if (slack) {
                row[2 * mi * mc + j * n + i] = 1.0;
            }
            lp.Aeq.insert(lp.Aeq.end(), row.begin(), row.end());
            lp.beq.push_back(Gin[i * mi + j]);
        }
    }
}

/// The inequalities |x| <= y of the variables x from `first` and y behind them, as x - y <= 0 and
/// -x - y <= 0.
void aux_add_absolute_values(LinProg &lp, int64_t first, int64_t block) {
    for (int64_t v = first; v < first + block; ++v) {
        for (const double sign : {1.0, -1.0}) {
            std::vector<double> row(lp.n, 0.0);
            row[v] = sign;
            row[block + v] = -1.0;
            lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
            lp.bineq.push_back(0.0);
        }
    }
}

/// The inequalities that the row sums of Lambda are at most tau.
void aux_add_row_sums(LinProg &lp, int64_t block, int64_t mc, int64_t mi) {
    for (int64_t k = 0; k < mc; ++k) {
        std::vector<double> row(lp.n, 0.0);
        for (int64_t j = 0; j < mi; ++j) {
            row[block + j * mc + k] = 1.0;
        }
        row.back() = -1.0;
        lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
        lp.bineq.push_back(0.0);
    }
}

/// The inequalities |D| <= its absolute values, and those of every row of D sum to at most its
/// slack; D from `first`, its absolute values behind it. Nothing without a slack.
void aux_add_slack(LinProg &lp, int64_t first, const std::vector<double> &slack, int64_t mi) {
    const int64_t n = int64_t(slack.size()), count = n * mi;
    aux_add_absolute_values(lp, first, count);
    for (int64_t i = 0; i < n; ++i) {
        std::vector<double> row(lp.n, 0.0);
        for (int64_t j = 0; j < mi; ++j) {
            row[first + count + j * n + i] = 1.0;
        }
        lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
        lp.bineq.push_back(slack[i]);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

double priv_containment_sadraddini_tedrake(const HostZonotope &inner, const HostZonotope &outer,
                                           const std::vector<double> &slack) {
    // 1. the numbers of generators of the inner (plus the center offset) and the outer set
    const int64_t mi = inner.m + 1, mc = outer.m;
    // 2. the inner generators and the offset of the centers, as one matrix
    const std::vector<double> Gin = aux_inner_matrix(inner, outer);
    // 3. the program in Gamma, Lambda, the slack and tau that minimizes tau
    const int64_t block = mc * mi, extra = slack.empty() ? 0 : inner.n * mi;
    LinProg lp = aux_program(block, extra);
    // 4. G_out Gamma + D = G_in
    aux_add_equalities(lp, outer, Gin, inner.n, mi, !slack.empty());
    // 5. |Gamma| <= Lambda
    aux_add_absolute_values(lp, 0, block);
    // 6. the row sums of Lambda are at most tau
    aux_add_row_sums(lp, block, mc, mi);
    // 7. |D| within its slack
    aux_add_slack(lp, 2 * block, slack, mi);
    // 8. the solution of the program with scaled rows
    const LinProgResult r = linprog(linprog_scale_rows(lp), false);
    // 9. the least row sum, or infinity without a solution
    return r.status == LinProgResult::Status::optimal ? r.fval
                                                      : std::numeric_limits<double>::infinity();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
