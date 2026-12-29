// interval_matrix - lean::IntervalMatrix and its oracle operations
//
// See also: lean/interval_matrix.h, lean/request.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval_matrix.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/mat_zonotope.h"
#include "cora/global/oracle/tensor.h"

#include "cora/global/oracle/request.h"

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The matrix `value` of the response to `op` on the operands.
Tensor aux_value(const char *op, std::initializer_list<Operand> operands) {
    return ask(op, operands).get<Tensor>("value");
}

// The interval matrix `IM` of the response to `op` on the operands.
Interval aux_matrix(const char *op, std::initializer_list<Operand> operands) {
    return ask(op, operands).get<Interval>("IM");
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Matrices of the set.
Tensor IntervalMatrix::abs() const { return aux_value("intervalMatrix.abs", {{"IM", bounds_}}); }
Tensor IntervalMatrix::infimum() const {
    return aux_value("intervalMatrix.infimum", {{"IM", bounds_}});
}
Tensor IntervalMatrix::supremum() const {
    return aux_value("intervalMatrix.supremum", {{"IM", bounds_}});
}
Tensor IntervalMatrix::rad() const { return aux_value("intervalMatrix.rad", {{"IM", bounds_}}); }
Interval IntervalMatrix::center() const {
    return aux_matrix("intervalMatrix.center", {{"IM", bounds_}});
}
bool IntervalMatrix::contains(const Tensor &M, double tol) const {
    return ask("intervalMatrix.contains", {{"IM", bounds_}, {"M", M}, {"tol", tol}})
        .get<bool>("contains");
}

// Sums and the set's own queries.
Interval IntervalMatrix::plus(const Interval &B) const {
    return aux_matrix("intervalMatrix.plus", {{"IM", bounds_}, {"IM2", B}});
}
bool IntervalMatrix::representsa(const std::string &type, double tol) const {
    return ask("intervalMatrix.representsa",
               {{"IM", bounds_}, {"type", type}, {"tol", number(tol)}})
        .get<bool>("value");
}
MatrixVertices IntervalMatrix::vertices() const {
    const Reply reply = ask("intervalMatrix.vertices", {{"IM", bounds_}});
    return {reply.get<std::vector<Tensor>>("V"), reply.get<Interval>("E")};
}
MatZonotope IntervalMatrix::mat_zonotope() const {
    return ask("intervalMatrix.matZonotope", {{"IM", bounds_}}).get<MatZonotope>("mZ");
}
double IntervalMatrix::volume() const {
    return ask("intervalMatrix.volume", {{"IM", bounds_}}).get<double>("value");
}

// Squares, powers and products.
Interval IntervalMatrix::exact_square() const {
    return aux_matrix("intervalMatrix.exactSquare", {{"IM", bounds_}});
}
std::pair<Interval, Interval> IntervalMatrix::dependent_terms(double r) const {
    const Reply reply = ask("intervalMatrix.dependentTerms", {{"IM", bounds_}, {"r", r}});
    return {reply.get<Interval>("intSq"), reply.get<Interval>("intH")};
}
Interval IntervalMatrix::matrix_power(int64_t exponent) const {
    return aux_matrix("intervalMatrix.mpower", {{"IM", bounds_}, {"exponent", exponent}});
}
Interval IntervalMatrix::powers(const Interval &P, int64_t k) const {
    return aux_matrix("intervalMatrix.powers", {{"IM", bounds_}, {"IM2", P}, {"k", k}});
}
Interval IntervalMatrix::matmul(const Interval &B) const {
    return aux_matrix("intervalMatrix.mtimes", {{"IM", bounds_}, {"IM2", B}});
}

// The matrix exponential.
Interval IntervalMatrix::expm_independent(int64_t max_order) const {
    return aux_matrix("intervalMatrix.expmInd", {{"IM", bounds_}, {"maxOrder", max_order}});
}
Interval IntervalMatrix::expm_dependent(int64_t max_order) const {
    return aux_matrix("intervalMatrix.expmDependent", {{"IM", bounds_}, {"maxOrder", max_order}});
}
// The two parts of a split series.
std::pair<Interval, Interval> IntervalMatrix::expm_split(bool dependent, int64_t order,
                                                         int64_t max_order) const {
    const Reply reply =
        ask(dependent ? "intervalMatrix.expmMixedSum" : "intervalMatrix.expmIndMixedSum",
            {{"IM", bounds_}, {"order", order}, {"maxOrder", max_order}});
    return {reply.get<Interval>("IM"), reply.get<Interval>("IM2")};
}
std::optional<Interval> IntervalMatrix::expm_series(int64_t max_order, int64_t style,
                                                    int64_t scaling) const {
    return ask("intervalMatrix.expmSeries",
               {{"IM", bounds_}, {"maxOrder", max_order}, {"style", style}, {"scaling", scaling}})
        .get<std::optional<Interval>>("IM");
}
Interval IntervalMatrix::expm_sum(int64_t max_order) const {
    return aux_matrix("intervalMatrix.expmSum", {{"IM", bounds_}, {"maxOrder", max_order}});
}
std::optional<Interval> IntervalMatrix::exponential_remainder(int64_t max_order) const {
    return ask("intervalMatrix.exponentialRemainder", {{"IM", bounds_}, {"maxOrder", max_order}})
        .get<std::optional<Interval>>("IM");
}

// Norms.
double IntervalMatrix::infinity_norm() const {
    return ask("intervalMatrix.infNorm", {{"IM", bounds_}}).get<double>("value");
}
double IntervalMatrix::expm_norm_infinity(double t) const {
    return ask("intervalMatrix.expmNormInf", {{"IM", bounds_}, {"t", t}})
        .get<double>("value");
}
double IntervalMatrix::norm(const std::string &type, int64_t steps) const {
    return ask("intervalMatrix.norm", {{"IM", bounds_}, {"type", type}, {"steps", steps}})
        .get<double>("value");
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
