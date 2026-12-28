// priv_regions - the unsafe regions of a predicate, as robustness and its gradient use them
//
// Syntax:
//           std::vector<StlRegion> regions = priv_unsafe_regions(pred, names);
//
// Inputs:
//           pred - a non-temporal formula
//           names - the variables, one per column of the states
//
// Outputs:
//           regions - the sets whose union is the complement of the states that satisfy pred
//
// See also: stl.h
//
// References: none (see robustness.cpp)

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       24-November-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@stl/robustness.m
// CORA: specification/@stl/gradientRobustness.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "specification/stl/private/priv_regions.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/specification/stl.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The safe sets ----------------------------------------------------------------------

/// The linear form c x + d of an expression over the columns names.
void aux_linear(const StlExpr &e, const std::vector<std::string> &names, std::vector<double> &c,
                double &d) {
    c.assign(names.size(), 0.0);
    d = 0;
    const StlExprKind k = e.kind();
    if (k == StlExprKind::number) {
        d = e.value();
    } else if (k == StlExprKind::variable) {
        c[static_cast<std::size_t>(std::find(names.begin(), names.end(), e.name()) -
                                   names.begin())] = 1;
    } else if (k == StlExprKind::add || k == StlExprKind::sub) {
        std::vector<double> c2;
        double d2 = 0;
        aux_linear(e.left(), names, c, d);
        aux_linear(e.right(), names, c2, d2);
        const double s = k == StlExprKind::add ? 1 : -1;
        for (std::size_t i = 0; i < c.size(); ++i) {
            c[i] += s * c2[i];
        }
        d += s * d2;
    } else if (k == StlExprKind::mul) {
        // the numeric factor scales the other
        const bool left_number = e.left().kind() == StlExprKind::number;
        const double a = (left_number ? e.left() : e.right()).value();
        aux_linear(left_number ? e.right() : e.left(), names, c, d);
        for (double &v : c) {
            v *= a;
        }
        d *= a;
    } else {
        CORA_FAIL(Error::not_supported, "the comparison is not linear");
    }
}

/// The comparisons of a conjunction.
void aux_cube(const Stl &clause, std::vector<Stl> &comps) {
    if (clause.kind() == StlKind::comparison) {
        comps.push_back(clause);
    } else if (clause.kind() == StlKind::and_) {
        aux_cube(clause.lhs(), comps);
        aux_cube(clause.rhs(), comps);
    } else {
        CORA_FAIL(Error::not_supported, "conversion to a set is not supported");
    }
}

/// The safe set of a clause as one region of rows: c x <= d, or the level set.
StlRegion aux_safe_set(const Stl &clause, const std::vector<std::string> &names) {
    std::vector<Stl> comps;
    aux_cube(clause, comps);
    StlRegion R;
    R.level = !clause.is_linear_predicate();
    for (const Stl &s : comps) {
        const bool less = s.cmp() == StlCmp::lt || s.cmp() == StlCmp::le;
        StlRow row;
        row.linear = !R.level;
        if (R.level) {
            row.e1 = s.expr_lhs(), row.e2 = s.expr_rhs(), row.sign = less ? 1 : -1;
        } else {
            std::vector<double> c2;
            double d1 = 0, d2 = 0;
            aux_linear(s.expr_lhs(), names, row.c, d1);
            aux_linear(s.expr_rhs(), names, c2, d2);
            for (std::size_t i = 0; i < c2.size(); ++i) {
                row.c[i] -= c2[i];
            }
            row.d = d2 - d1;
            // a greater-than reads -c x <= -d
            if (!less) {
                for (double &v : row.c) {
                    v = -v;
                }
                row.d = -row.d;
            }
        }
        R.rows.push_back(row);
    }
    return R;
}


// The unsafe regions ------------------------------------------------------------------------------

/// The regions of the reversed constraints of a safe set.
std::vector<StlRegion> aux_reverse(const StlRegion &S) {
    std::vector<StlRegion> out;
    for (const StlRow &row : S.rows) {
        StlRow r = row;
        if (row.linear) {
            // ~polytope(A, b) is polytope(-A, -b - eps)
            for (double &v : r.c) {
                v = -v;
            }
            r.d = -row.d - machine_eps();
        } else {
            r.sign = -row.sign;
        }
        out.push_back({{r}, S.level});
    }
    return out;
}

/// The rows of a region as a polytope.
CORA_FROM_NUMBERS Polytope aux_polytope(const StlRegion &R, std::size_t n) {
    std::vector<double> A, b;
    for (const StlRow &row : R.rows) {
        A.insert(A.end(), row.c.begin(), row.c.end());
        b.push_back(row.d);
    }
    const int64_t m = static_cast<int64_t>(b.size());
    return Polytope(Tensor::from_data(A, {m, static_cast<int64_t>(n)}), Tensor::from_data(b, {m}));
}

/// The pairs of a region of each list; two polytopes that do not meet are dropped.
std::vector<StlRegion> aux_join(const std::vector<StlRegion> &list,
                                const std::vector<StlRegion> &next, std::size_t n) {
    std::vector<StlRegion> joined;
    for (const StlRegion &b : next) {
        for (const StlRegion &a : list) {
            StlRegion both = a;
            both.rows.insert(both.rows.end(), b.rows.begin(), b.rows.end());
            both.level = a.level || b.level;
            if (both.level || aux_polytope(a, n).is_intersecting(aux_polytope(b, n), "exact",
                                                                 numerics::kStlPolytopeMeet)) {
                joined.push_back(both);
            }
        }
    }
    return joined;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The unsafe regions of a predicate: the complement of its safe regions.
std::vector<StlRegion> priv_unsafe_regions(const Stl &pred, const std::vector<std::string> &names) {
    // 1. the safe sets of the predicate
    const std::vector<Stl> clauses = pred.disjunctive_normal_form().get_clauses("dnf");
    // 2. the reversed constraints of the first
    std::vector<StlRegion> list = aux_reverse(aux_safe_set(clauses[0], names));
    // 3. a union of safe sets: all combinations of one reversed constraint of each
    for (std::size_t i = 1; i < clauses.size(); ++i) {
        list = aux_join(list, aux_reverse(aux_safe_set(clauses[i], names)), names.size());
    }
    // 4. the regions
    return list;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
