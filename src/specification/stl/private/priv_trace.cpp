// priv_trace - a sampled trace of states read against the variables of a formula
//
// Syntax:
//           StlTrace tr = priv_trace(phi, x, t, "robustness");
//
// Inputs:
//           phi - the formula whose variables name the columns
//           x - the states, one row per time (m, n)
//           t - the times, one per row of x
//           op - the name of the operation, for the messages
//
// Outputs:
//           tr - the trace on the host: the names of the columns, the sizes, the numbers
//
// See also: priv_trace.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

// CORA.cpp only: CORA reads the columns of x through contains(vars, name)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "specification/stl/private/priv_trace.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/stl.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The variables -----------------------------------------------------------------------------------

/// The variables below an expression: the names, and the largest index per stem.
void aux_expr_vars(const StlExpr &e, std::map<std::string, int64_t> &stems,
                   std::vector<std::string> &plain) {
    const StlExprKind k = e.kind();
    if (k == StlExprKind::number) {
        return;
    }
    if (k == StlExprKind::variable) {
        const std::string digits = std::to_string(e.index() + 1);
        const std::string &name = e.name();
        // x3 of index 2 belongs to the stem x; a name of another form stands alone
        if (name.size() > digits.size() &&
            name.compare(name.size() - digits.size(), digits.size(), digits) == 0) {
            int64_t &top = stems[name.substr(0, name.size() - digits.size())];
            top = std::max(top, e.index() + 1);
        } else {
            plain.push_back(name);
        }
        return;
    }
    aux_expr_vars(e.left(), stems, plain);
    if (k != StlExprKind::pow) {
        aux_expr_vars(e.right(), stems, plain);
    }
}

/// The variables below a formula.
void aux_formula_vars(const Stl &phi, std::map<std::string, int64_t> &stems,
                      std::vector<std::string> &plain) {
    const StlKind k = phi.kind();
    if (k == StlKind::true_ || k == StlKind::false_) {
        return;
    }
    if (k == StlKind::comparison) {
        aux_expr_vars(phi.expr_lhs(), stems, plain);
        aux_expr_vars(phi.expr_rhs(), stems, plain);
        return;
    }
    aux_formula_vars(phi.lhs(), stems, plain);
    const bool unary =
        k == StlKind::not_ || k == StlKind::next || k == StlKind::finally || k == StlKind::globally;
    if (!unary) {
        aux_formula_vars(phi.rhs(), stems, plain);
    }
}


// The checks and the values -----------------------------------------------------------------------

/// Refuses a trace of the wrong shape: x is (m, n) with one time per row, m >= 1, and has a column
/// for every variable of the formula.
void aux_check_trace(const Tensor &x, const std::vector<double> &t, std::size_t variables,
                     const char *op) {
    if (!(x.ndim() == 2 && static_cast<std::size_t>(x.shape()[0]) == t.size() && !t.empty())) {
        CORA_FAIL(Error::wrong_value,
                  std::string(op) + ": give x as (m, n) and one time per row, m >= 1");
    }
    if (static_cast<std::size_t>(x.shape()[1]) < variables) {
        CORA_FAIL(Error::wrong_value,
                  std::string(op) + ": x has fewer columns than the formula has variables");
    }
}

/// The repeated product from 1, no libm pow (bit for bit with CORALean); 1/x^k below 0.
double aux_int_power(double a, int64_t exponent) {
    double prod = 1;
    const int64_t k_abs = exponent < 0 ? -exponent : exponent;
    for (int64_t i = 0; i < k_abs; ++i) {
        prod *= a;
    }
    return exponent < 0 ? 1 / prod : prod;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The names of the columns of a trace for a formula: the plain variables and the indexed ones
/// (x1, x2, ... up to the largest index used), sorted.
std::vector<std::string> priv_trace_names(const Stl &phi) {
    // 1. the stems of the indexed variables with their largest index, and the plain names
    std::map<std::string, int64_t> stems;
    std::vector<std::string> names;
    // 2. the variables below the formula
    aux_formula_vars(phi, stems, names);
    // 3. every index of a stem up to its largest
    for (const auto &[stem, top] : stems) {
        for (int64_t i = 1; i <= top; ++i) {
            names.push_back(stem + std::to_string(i));
        }
    }
    // 4. the names in the order of the columns
    stl_sort_names(names);
    // 5. the names
    return names;
}

/// A sampled trace x (m, n) at the times t, with the columns named by the variables of phi.
StlTrace priv_trace(const Stl &phi, const Tensor &x, const std::vector<double> &t, const char *op) {
    // 1. the trace, with one column for each variable
    StlTrace tr;
    tr.names = priv_trace_names(phi);
    // 2. refused unless x is (m, n) with one time per row and a column per variable
    aux_check_trace(x, t, tr.names.size(), op);
    // 3. the sizes
    tr.m = t.size();
    tr.n = static_cast<std::size_t>(x.shape()[1]);
    // 4. the numbers on the host, where the algorithms of the trace read them
    tr.x = x.data();
    tr.t = t;
    // 5. the trace
    return tr;
}


// The values of the expressions -------------------------------------------------------------------

/// The value of an expression at one state, its variables read from the columns named by `names`.
// NOLINT(length): one case per kind of expression
double priv_eval(const StlExpr &e, const std::vector<std::string> &names, const double *state) {
    // 1. the kind of the expression
    const StlExprKind k = e.kind();
    // 2. a number is its value
    if (k == StlExprKind::number) {
        return e.value();
    }
    // 3. a variable is the entry of the state in its column
    if (k == StlExprKind::variable) {
        return state[std::find(names.begin(), names.end(), e.name()) - names.begin()];
    }
    // 4. the value of the left operand
    const double a = priv_eval(e.left(), names, state);
    // 5. a power is the repeated product of the operand
    if (k == StlExprKind::pow) {
        return aux_int_power(a, e.exponent());
    }
    // 6. the value of the right operand
    const double b = priv_eval(e.right(), names, state);
    // 7. a sum
    if (k == StlExprKind::add) {
        return a + b;
    }
    // 8. a difference
    if (k == StlExprKind::sub) {
        return a - b;
    }
    // 9. a product
    return a * b;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
