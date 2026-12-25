// priv_domain - the check that the dynamics are defined and smooth on a box
//
// See also: priv_domain.h

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: CORALean's domain check of the nonlinear reach (DynExpr.isRegularCheck).
// CORA.cpp: coracpp/expr/enclose

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/nonlinear_sys/private/priv_domain.h"

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "global/expr/private/priv_expr_maker.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The decisions -----------------------------------------------------------------------------------

/// x^k by repeated multiplication, k >= 1: 0 where a derivative's divisor underflows.
double aux_power(double x, int k) {
    double p = x;
    for (int i = 1; i < k; ++i) {
        p *= x;
    }
    return p;
}

/// Whether the range [lo, hi] excludes 0 and its k-th power stays away from 0.
bool aux_away_from_zero(double lo, double hi, int k) {
    if (!(lo > 0 || hi < 0)) {
        return false;
    }
    return aux_power(lo > 0 ? lo : -hi, k) > 0;
}

/// Whether tan has no pole on [lo, hi]: narrower than 3.125 (a lower bound of pi), with
/// the cosine of one strict sign at both ends.
bool aux_tan_regular(double lo, double hi) {
    const double cl = std::cos(lo), ch = std::cos(hi);
    return hi - lo < 3.125 && ((cl > 0 && ch > 0) || (cl < 0 && ch < 0));
}

/// Whether the operation and its derivatives are defined on the range [lo, hi] of its argument.
bool aux_regular(const PartialOperation &p, double lo, double hi) {
    switch (p.op) {
    // the derivatives of a quotient divide by the divisor alone
    case ExprOp::div:
        return aux_away_from_zero(lo, hi, 1);
    case ExprOp::pow:
        return aux_away_from_zero(lo, hi, -p.exponent + (p.variable ? 2 : 0));
    case ExprOp::log:
    case ExprOp::rpow:
        return lo > 0;
    case ExprOp::tan:
        return aux_tan_regular(lo, hi);
    case ExprOp::atan:
        return !std::isnan(lo) && !std::isnan(hi);
    // the inverse functions: the open domain of their derivatives
    case ExprOp::acosh:
        return lo > 1;
    default:
        return lo > -1 && hi < 1;
    }
}


// The collection ----------------------------------------------------------------------------------

/// Whether the node is an operation of two operands.
bool aux_is_binary(ExprOp op) {
    return op == ExprOp::add || op == ExprOp::sub || op == ExprOp::mul || op == ExprOp::div;
}

/// Whether the operation is only defined on part of the reals (atan only where it is not NaN).
bool aux_is_partial(ExprOp op, int exponent) {
    switch (op) {
    case ExprOp::div:
    case ExprOp::rpow:
    case ExprOp::log:
    case ExprOp::tan:
    case ExprOp::atan:
    case ExprOp::asin:
    case ExprOp::acos:
    case ExprOp::atanh:
    case ExprOp::acosh:
        return true;
    case ExprOp::pow:
        return exponent < 0;
    default:
        return false;
    }
}

/// The walk over the trees: whether a node depends on a variable, each node once.
struct Collector {
    std::vector<PartialOperation> found;
    std::unordered_map<const void *, bool> seen;
    bool rounded = false, slope = false, divides = false; // as ProvenModel

    bool visit(const Expr &e) {
        const auto done = seen.find(e.id());
        if (done != seen.end()) {
            return done->second;
        }
        const ExprView v = e.view();
        bool variable = v.op == ExprOp::var;
        if (v.op != ExprOp::var && v.op != ExprOp::constant) {
            const bool a = visit(v.a);
            const bool b = aux_is_binary(v.op) && visit(v.b);
            variable = a || b;
            // the inner operations are collected before this one
            const bool divisor = v.op == ExprOp::div;
            divides = divides || divisor;
            const bool by_constant = divisor && v.b.view().op == ExprOp::constant &&
                                     aux_away_from_zero(v.b.view().value, v.b.view().value, 1);
            rounded = rounded || (v.op == ExprOp::rpow && v.value == 0.5) ||
                      (v.op == ExprOp::pow && std::abs(v.index) >= 4);
            slope = slope || (v.op == ExprOp::rpow && v.value == 0.5);
            if (aux_is_partial(v.op, v.index) && !by_constant) {
                const bool smooth = v.op == ExprOp::rpow && v.value > 2;
                found.push_back({v.op, divisor ? v.b : v.a, v.index, divisor ? b : a, smooth});
            }
        }
        seen.emplace(e.id(), variable);
        return variable;
    }
};


/// The derivatives of an f with partial operations or a division by priv_diff, one tree per pair
/// of variables:
/// the Hessian entries (j, k) and (k, j) are derived by the lower variable first.
void aux_derive(ProvenModel &model, const std::vector<Expr> &f, int64_t r, int64_t d) {
    if (model.partial.empty() && !model.divides) {
        return;
    }
    for (int64_t i = 0; i < r; ++i) {
        for (int64_t j = 0; j < d; ++j) {
            const Expr first = priv_diff(f[std::size_t(i)], int(j));
            model.jacobian[std::size_t(i * d + j)] = first;
            for (int64_t k = j; k < d; ++k) {
                const Expr second = priv_diff(first, int(k));
                model.hessian[std::size_t((i * d + j) * d + k)] = second;
                model.hessian[std::size_t((i * d + k) * d + j)] = second;
            }
        }
    }
}


// The shared nodes --------------------------------------------------------------------------------

/// One node per distinct tree: equal subtrees become the same node, which is enclosed once.
struct Interner {
    std::map<std::tuple<int, double, int, const void *, const void *>, Expr> nodes;
    std::unordered_map<const void *, Expr> done;

    Expr operator()(const Expr &e) {
        const auto found = done.find(e.id());
        if (found != done.end()) {
            return found->second;
        }
        const ExprView v = e.view();
        const bool leaf = v.op == ExprOp::constant || v.op == ExprOp::var;
        const Expr a = leaf ? v.a : (*this)(v.a);
        const Expr b = !leaf && aux_is_binary(v.op) ? (*this)(v.b) : v.b;
        // shared operands: identities tell trees apart; interval + and * commute to the last bit
        const bool swapped = (v.op == ExprOp::add || v.op == ExprOp::mul) &&
                             std::less<const void *>{}(b.id(), a.id());
        const auto key = std::make_tuple(int(v.op), v.value, v.index, swapped ? b.id() : a.id(),
                                         swapped ? a.id() : b.id());
        auto at = nodes.find(key);
        if (at == nodes.end()) {
            at = nodes.emplace(key, leaf ? e : ExprMaker::make(v.op, a, b, v.value, v.index)).first;
        }
        done.emplace(e.id(), at->second);
        return at->second;
    }
};

/// The trees of the model with equal subtrees shared: the same values, less work.
void aux_share(ProvenModel &model) {
    if (model.partial.empty() && !model.divides) {
        return;
    }
    Interner intern;
    for (std::vector<Expr> *trees : {&model.jacobian, &model.hessian}) {
        for (Expr &e : *trees) {
            e = intern(e);
        }
    }
}


// The model ---------------------------------------------------------------------------------------

/// The model of the trees of f with the system's derivatives, before those of a partial f.
ProvenModel aux_collect(const std::vector<Expr> &f, const std::vector<Expr> &jacobian,
                        const std::vector<Expr> &hessian) {
    Collector collect;
    for (const Expr &e : f) {
        collect.visit(e);
    }
    return {std::move(collect.found), jacobian,      hessian,
            collect.rounded,          collect.slope, collect.divides};
}


// The message -------------------------------------------------------------------------------------

/// The operation in words, and what its argument must do.
std::pair<std::string, std::string> aux_words(const PartialOperation &p) {
    switch (p.op) {
    // the operations CORALean checks
    case ExprOp::div:
        return {"a division", "the divisor must exclude 0"};
    case ExprOp::pow:
        return {"a negative power", "the base must exclude 0"};
    case ExprOp::log:
        return {"log", "the argument must be above 0"};
    case ExprOp::rpow:
        return {"sqrt or a real power", "the argument must be above 0"};
    case ExprOp::tan:
        return {"tan", "the argument must have no pole"};
    case ExprOp::atan:
        return {"atan", "the argument must be a number"};
    // the inverse functions
    case ExprOp::acosh:
        return {"acosh", "the argument must be above 1"};
    case ExprOp::asin:
        return {"asin", "the argument must lie in (-1, 1)"};
    case ExprOp::acos:
        return {"acos", "the argument must lie in (-1, 1)"};
    default:
        return {"atanh", "the argument must lie in (-1, 1)"};
    }
}

/// The message: the operation, the argument, its range on the box and what it must do.
std::string aux_message(const PartialOperation &p, double lo, double hi, int64_t n) {
    const auto [operation, rule] = aux_words(p);
    const std::string argument = p.argument.to_string([n](int i) {
        return i < n ? "x" + std::to_string(i + 1) : "u" + std::to_string(i - n + 1);
    });
    std::ostringstream text;
    text << "a box of the run leaves the domain of " << operation << " in the dynamics: " << rule
         << ", but " << argument << " ranges over [" << lo << ", " << hi << "]";
    return text.str();
}

/// The message where a range of the dynamics or of a derivative is not finite.
std::string aux_overflow_message(double lo, double hi) {
    std::ostringstream text;
    text << "over a box of the run the dynamics or a derivative overflows: its range is [" << lo
         << ", " << hi << "]; lower t_final or the time_step, or start from a smaller set";
    return text.str();
}


// The check ---------------------------------------------------------------------------------------

/// The operations of the list on the variables z, each argument checked before the next, outer
/// one is enclosed.
void aux_check(const std::vector<PartialOperation> &operations, const std::vector<Range> &z,
               int64_t n) {
    for (const PartialOperation &p : operations) {
        const Range r = priv_enclose({p.argument}, z).front();
        const double lo = r.lo.item(), hi = r.hi.item();
        if (!aux_regular(p, lo, hi)) {
            CORA_FAIL(Error::out_of_domain, aux_message(p, lo, hi, n));
        }
    }
}

/// The check of the box as ranges of columns, none needed without a partial operation.
void aux_check_ranges(const std::vector<PartialOperation> &operations, const Range &x,
                      const std::optional<Range> &u, int64_t n) {
    if (!operations.empty()) {
        aux_check(operations, priv_range_variables(x, u), n);
    }
}

/// The same for the box as bounds, whose ranges are only built where a check is needed.
void aux_check_boxes(const std::vector<PartialOperation> &operations, const Tensor &like,
                     const Box &x, const std::optional<Box> &u, int64_t n) {
    if (operations.empty()) {
        return;
    }
    const auto range = [&](const Box &b) {
        return Range(priv_column(like, b.lo), priv_column(like, b.hi));
    };
    aux_check_ranges(operations, range(x), u ? std::optional<Range>(range(*u)) : std::nullopt, n);
}

/// Raises unless both ends of the range are finite.
void aux_check_finite(const Range &r) {
    const Vec lo = r.lo.data(), hi = r.hi.data();
    for (std::size_t i = 0; i < lo.size(); ++i) {
        if (!std::isfinite(lo[i]) || !std::isfinite(hi[i])) {
            CORA_FAIL(Error::reach_set_explosion, aux_overflow_message(lo[i], hi[i]));
        }
    }
}

/// The box of U joined with its center, none without inputs (m = 0).
std::optional<Box> aux_input_hull(const std::optional<sets::Zonotope> &U, int64_t m) {
    if (m == 0) {
        return std::nullopt;
    }
    return priv_hull(priv_zonotope_box(*U), U->center().expand_dims(-1).data());
}

/// The point u as a range, none without inputs.
std::optional<Range> aux_point_range(const Tensor &u, int64_t m) {
    if (m == 0) {
        return std::nullopt;
    }
    return Range(u.expand_dims(-1));
}

/// The operations of f with a domain, each node once.
std::vector<PartialOperation> aux_partial(const std::vector<Expr> &f) {
    Collector collect;
    for (const Expr &e : f) {
        collect.visit(e);
    }
    return collect.found;
}

/// All operations but the smooth powers.
std::vector<PartialOperation> aux_rough(const std::vector<PartialOperation> &operations) {
    std::vector<PartialOperation> out;
    for (const PartialOperation &p : operations) {
        if (!p.smooth) {
            out.push_back(p);
        }
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

const ProvenModel &priv_model(const NonlinearSys &sys) {
    // 1. the model the constructor made
    return *sys.model_;
}

std::shared_ptr<const ProvenModel> priv_make_model(const std::vector<Expr> &f,
                                                   const std::vector<Expr> &jacobian,
                                                   const std::vector<Expr> &hessian, int64_t r,
                                                   int64_t d) {
    // 1. the operations of f with a domain, each node once
    ProvenModel model = aux_collect(f, jacobian, hessian);
    // 2. with one, the derivatives by the proven rules, their equal subtrees shared
    aux_derive(model, f, r, d);
    aux_share(model);
    // 3. the model of the system
    return std::make_shared<const ProvenModel>(std::move(model));
}

void priv_check_domain(const NonlinearSys &sys, const Range &x, const std::optional<Range> &u) {
    // 1. the arguments of the partial operations over the box
    aux_check_ranges(priv_model(sys).partial, x, u, sys.dim());
}

void priv_check_domain(const NonlinearSys &sys, const Tensor &like, const Box &x,
                       const std::optional<Box> &u) {
    // 1. without a partial operation every box is regular: no ranges are built
    aux_check_boxes(priv_model(sys).partial, like, x, u, sys.dim());
}

void priv_check_finite(const std::vector<Range> &ranges) {
    // 1. every range
    for (const Range &r : ranges) {
        aux_check_finite(r);
    }
}

void priv_check_finite(const Hessians &ranges) {
    // 1. every entry that is not the constant 0
    for (const std::optional<Range> &r : ranges) {
        if (r) {
            aux_check_finite(*r);
        }
    }
}

void priv_check_twice_derivable(const NonlinearSys &sys, const Range &x,
                                const std::optional<Range> &u) {
    // 1. as the check of the runs, a smooth power apart
    aux_check_ranges(aux_rough(priv_model(sys).partial), x, u, sys.dim());
}

void priv_check_twice_derivable(const std::vector<Expr> &f, const std::vector<Range> &z) {
    // 1. the arguments of the operations of f with a domain over the box
    aux_check(aux_rough(aux_partial(f)), z, int64_t(z.size()));
}

void priv_check_window(const NonlinearSys &sys, const Tensor &like, const sets::Zonotope &Rmax,
                       const std::optional<sets::Zonotope> &U, const Vec &x_star) {
    // 1. the box of the window joined with x*, that of the inputs with their center
    priv_check_domain(sys, like, priv_hull(priv_zonotope_box(Rmax), x_star),
                      aux_input_hull(U, sys.input_dim()));
}

void priv_check_domain_point(const NonlinearSys &sys, const Tensor &x_star, const Tensor &u_star) {
    // 1. the check over the box of the point
    priv_check_domain(sys, Range(x_star.expand_dims(-1)), aux_point_range(u_star, sys.input_dim()));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
