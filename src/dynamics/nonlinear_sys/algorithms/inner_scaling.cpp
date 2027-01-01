// inner_scaling - the algorithm "inner_scaling" of NonlinearSys::reach
//
// The outer approximation from the polynomial zonotope of the initial parallelotope keeps its
// factors a: x(t) lies in {p(a) + GI b}, so the image of the face a_j = s lies in that set with
// a_j = s. The flow maps the interior of the parallelotope to the interior of its image, whose
// boundary is the image of the faces. A box I of factors whose set p(I) meets no face set, with
// one point p(a0) whose neighbourhood p(a0) + GI b meets none either, lies in the reachable set
// [1]. I is found factor by factor: bisection of the bound, proven by contraction. Inputs are
// states that stay constant on inp_changes + 1 equal parts of the horizon.
//
// Syntax:
//           ReachSet<Set> R = alg.run(sys, problem);
//
// Inputs:
//           sys - a nonlinear system
//           problem - the initial_set (a parallelotope), the input_set (a point or a
//             parallelotope zonotope) and t_final
//
// Outputs:
//           R.time_point - the initial set and the inner sets every time_step_inner (polynomial
//             zonotopes or empty sets)
//           R.outer_time_point - the zonotopes of the outer approximation at these times
//
// Guarantee: inner
//
// See also: inner_scaling.h, priv_inner_sets.h, ConPolyZono::is_empty_by_contraction
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Computing non-convex inner-approximations of reachable sets
//        for nonlinear continuous systems", CDC 2020.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinearSys/private/priv_reachInnerScaling.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/inner_scaling.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/within_tol.h"
#include "cora/sets/con_poly_zono/methods.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_inner_sets.h"
#include "global/horizon_step.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;
using cora::tensor::Expr;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The sets over the factors -----------------------------------------------------------------------

/// {c + sum_j a^E_j g_j + GI b}: the factors a of the initial set, G and GI one per column.
struct Poly {
    Eigen::VectorXd c;
    Eigen::MatrixXd G;
    Exponents E;
    Eigen::MatrixXd GI;
};

/// The factors of a set and the box they lie in.
struct Factors {
    Eigen::VectorXd lo, hi;
};

/// The generators of `pz` as columns, rows of the exponents over `ids`, and those with a factor
/// outside `ids` apart.
std::pair<Poly, std::vector<Eigen::Index>> aux_columns(const PolyZonotope &pz,
                                                       const std::vector<int64_t> &ids) {
    const Eigen::Index n = pz.center().size(0);
    const Eigen::Index h = Eigen::Index(pz.num_dependent());
    Poly P{priv_matrix_of(pz.center()), Eigen::MatrixXd(n, h), {}, Eigen::MatrixXd(n, 0)};
    if (h > 0) {
        P.G = priv_matrix_of(pz.generators()).transpose();
    }
    if (pz.independent_generators().size(0) > 0) {
        P.GI = priv_matrix_of(pz.independent_generators()).transpose();
    }
    std::vector<Eigen::Index> foreign;
    // the exponents over ids; a generator with another factor is kept apart
    for (Eigen::Index k = 0; k < h; ++k) {
        std::vector<int> row(ids.size(), 0);
        bool outside = false;
        for (std::size_t f = 0; f < pz.ids().size(); ++f) {
            const int e = pz.exponents()[std::size_t(k)][f];
            const auto at = std::find(ids.begin(), ids.end(), pz.ids()[f]);
            if (at != ids.end()) {
                row[std::size_t(at - ids.begin())] = e;
            } else {
                outside = outside || e > 0;
            }
        }
        P.E.push_back(row);
        if (outside) {
            foreign.push_back(k);
        }
    }
    return {P, foreign};
}

/// A with the columns of B appended.
Eigen::MatrixXd aux_append(const Eigen::MatrixXd &A, const Eigen::MatrixXd &B) {
    Eigen::MatrixXd out(A.rows(), A.cols() + B.cols());
    out << A, B;
    return out;
}

/// P with the generators of factors that are not of the initial set enclosed by a zonotope, which
/// joins the independent ones.
Poly aux_initial_factors(const PolyZonotope &pz, const std::vector<int64_t> &ids) {
    const auto [P, foreign] = aux_columns(pz, ids);
    if (foreign.empty()) {
        return P;
    }
    // the zonotope of the foreign generators: an even monomial reaches [0, 1]
    Poly out{P.c, Eigen::MatrixXd(P.G.rows(), P.G.cols() - Eigen::Index(foreign.size())), {}, P.GI};
    Eigen::MatrixXd Z(P.G.rows(), Eigen::Index(foreign.size()));
    Eigen::Index kept = 0;
    Eigen::Index moved = 0;
    for (Eigen::Index k = 0; k < P.G.cols(); ++k) {
        if (std::find(foreign.begin(), foreign.end(), k) == foreign.end()) {
            out.G.col(kept++) = P.G.col(k);
            out.E.push_back(P.E[std::size_t(k)]);
            continue;
        }
        bool even = true;
        for (const int e : pz.exponents()[std::size_t(k)]) {
            even = even && e % 2 == 0;
        }
        Z.col(moved++) = (even ? 0.5 : 1.0) * P.G.col(k);
        if (even) {
            out.c += 0.5 * P.G.col(k);
        }
    }
    out.GI = aux_append(out.GI, Z);
    return out;
}

/// The dependent generators reduced to `order` per state: the smallest become independent.
Poly aux_reduce_dependent(const Poly &P, int order) {
    const Eigen::Index keep = P.c.size() * Eigen::Index(order);
    if (P.G.cols() <= keep) {
        return P;
    }
    std::vector<Eigen::Index> by_length(std::size_t(P.G.cols()));
    for (std::size_t k = 0; k < by_length.size(); ++k) {
        by_length[k] = Eigen::Index(k);
    }
    std::stable_sort(by_length.begin(), by_length.end(), [&](Eigen::Index a, Eigen::Index b) {
        return P.G.col(a).squaredNorm() > P.G.col(b).squaredNorm();
    });
    Poly out{P.c, Eigen::MatrixXd(P.c.size(), keep), {}, P.GI};
    Eigen::MatrixXd rest(P.c.size(), P.G.cols() - keep);
    for (Eigen::Index k = 0; k < P.G.cols(); ++k) {
        const Eigen::Index at = by_length[std::size_t(k)];
        if (k < keep) {
            out.G.col(k) = P.G.col(at);
            out.E.push_back(P.E[std::size_t(at)]);
        } else {
            rest.col(k - keep) = P.G.col(at);
        }
    }
    out.GI = aux_append(out.GI, rest);
    return out;
}

/// The independent generators enclosed by a box in the principal axes of the dependent ones.
Poly aux_box_independent(Poly P) {
    if (P.GI.cols() <= P.c.size()) {
        return P;
    }
    Eigen::MatrixXd M(P.c.size(), 2 * P.G.cols());
    M << -P.G, P.G;
    Eigen::MatrixXd B = Eigen::MatrixXd::Identity(P.c.size(), P.c.size());
    if (P.G.cols() > 0) {
        B = Eigen::JacobiSVD<Eigen::MatrixXd>(M, Eigen::ComputeFullU).matrixU();
    }
    const Eigen::VectorXd radius = (B.transpose() * P.GI).cwiseAbs().rowwise().sum();
    P.GI = B * radius.asDiagonal();
    return P;
}


// Disjointness ------------------------------------------------------------------------------------

/// The rows -b + A x^EC = 0 that hold where a point of `left` is one of `right`.
struct Rows {
    Eigen::MatrixXd A;
    Eigen::VectorXd b;
    Exponents EC;
    Factors domain;
};

/// The rows of left - right = 0 over the factors of both: left's a (in its box) and b, then
/// right's.
Rows aux_rows(const Poly &left, const Factors &left_box, const Poly &right,
              const Factors &right_box) {
    const Eigen::Index pl = left_box.lo.size();
    const Eigen::Index pr = right_box.lo.size();
    const Eigen::Index p = pl + left.GI.cols() + pr + right.GI.cols();
    Rows rows{aux_append(aux_append(left.G, left.GI), aux_append(-right.G, -right.GI)),
              right.c - left.c,
              {},
              {Eigen::VectorXd::Constant(p, -1.0), Eigen::VectorXd::Constant(p, 1.0)}};
    // the monomials: those of the dependent generators, one factor per independent one
    const auto add = [&](const Poly &P, Eigen::Index first, Eigen::Index factors) {
        for (const std::vector<int> &e : P.E) {
            std::vector<int> row(std::size_t(p), 0);
            std::copy(e.begin(), e.end(), row.begin() + std::ptrdiff_t(first));
            rows.EC.push_back(row);
        }
        for (Eigen::Index k = 0; k < P.GI.cols(); ++k) {
            std::vector<int> row(std::size_t(p), 0);
            row[std::size_t(first + factors + k)] = 1;
            rows.EC.push_back(row);
        }
    };
    add(left, 0, pl);
    add(right, pl + left.GI.cols(), pr);
    rows.domain.lo.head(pl) = left_box.lo;
    rows.domain.hi.head(pl) = left_box.hi;
    rows.domain.lo.segment(pl + left.GI.cols(), pr) = right_box.lo;
    rows.domain.hi.segment(pl + left.GI.cols(), pr) = right_box.hi;
    return rows;
}

/// The contraction of the rows and how the domain is split.
struct Contraction {
    Tensor A, b;
    const Exponents *EC;
    std::string method;
    int iterations;
};

/// Whether no point of the domain solves the rows: contracted, then halved along its longest side
/// up to `depth` times.
bool aux_no_solution(const Contraction &c, Interval domain, int depth) {
    const auto &contract = methods::con_poly_zono_contraction();
    for (int i = 0; i < c.iterations; ++i) {
        const std::optional<Interval> cut = contract.call(c.method, c.A, c.b, *c.EC, domain);
        if (!cut) {
            return true;
        }
        const bool same =
            cut->inf().data() == domain.inf().data() && cut->sup().data() == domain.sup().data();
        domain = *cut;
        if (same) {
            break;
        }
    }
    if (depth <= 0) {
        return false;
    }
    const auto [lower, upper] = domain.split(int64_t(domain.half_width().argmax(-1).item()));
    return aux_no_solution(c, lower, depth - 1) && aux_no_solution(c, upper, depth - 1);
}

/// What the proofs that two sets are disjoint take.
struct Prover {
    Tensor like;
    std::string method;
    int iterations, splits;

    /// Whether no point of `left` over its box is one of `right` over its box.
    bool disjoint(const Poly &left, const Factors &left_box, const Poly &right,
                  const Factors &right_box) const {
        const Rows rows = aux_rows(left, left_box, right, right_box);
        if (rows.EC.empty()) {
            return rows.b.cwiseAbs().maxCoeff() > 0.0;
        }
        const Contraction c{priv_tensor_of(like, rows.A), priv_tensor_of(like, rows.b).squeeze(-1),
                            &rows.EC, method, iterations};
        const Interval domain(priv_tensor_of(like, rows.domain.lo).squeeze(-1),
                              priv_tensor_of(like, rows.domain.hi).squeeze(-1));
        return aux_no_solution(c, domain, splits);
    }
};


// The box of factors ------------------------------------------------------------------------------

/// The box of the face a_j = s.
Factors aux_face(Eigen::Index p, Eigen::Index j, double s) {
    Factors f{Eigen::VectorXd::Constant(p, -1.0), Eigen::VectorXd::Constant(p, 1.0)};
    f.lo(j) = s;
    f.hi(j) = s;
    return f;
}

/// P without its independent generators.
Poly aux_dependent(const Poly &P) { return {P.c, P.G, P.E, Eigen::MatrixXd(P.c.size(), 0)}; }

/// The bound of a_j on the side s up to which p(box) is proven to miss the face set a_j = s, by
/// bisection; none if no such box of a width is proven.
std::optional<double> aux_bound(const Poly &R, Factors box, Eigen::Index j, double s,
                                const Prover &prover) {
    const Poly inner = aux_dependent(R);
    const Factors face = aux_face(box.lo.size(), j, s);
    const double start = s > 0 ? box.lo(j) : box.hi(j);
    const double end = s > 0 ? box.hi(j) : box.lo(j);
    const auto proven = [&](double v) {
        Factors part = box;
        (s > 0 ? part.hi : part.lo)(j) = v;
        return prover.disjoint(inner, part, R, face);
    };
    if (proven(end)) {
        return end;
    }
    double good = start;
    double bad = end;
    for (int it = 0; it < 8; ++it) {
        const double mid = 0.5 * (good + bad);
        (proven(mid) ? good : bad) = mid;
    }
    if (good == start) {
        return std::nullopt;
    }
    return good;
}

/// Whether the point p(a0) of the box, with the independent generators around it, misses every
/// face set: then p(a0) lies where the flow of a0 does.
bool aux_has_inner_point(const Poly &R, const Factors &box, const Prover &prover) {
    const Eigen::VectorXd a0 = 0.5 * (box.lo + box.hi);
    const Factors point{a0, a0};
    for (Eigen::Index j = 0; j < a0.size(); ++j) {
        for (const double s : {1.0, -1.0}) {
            if (!prover.disjoint(R, point, R, aux_face(a0.size(), j, s))) {
                return false;
            }
        }
    }
    return true;
}

/// The box of factors whose dependent part lies in the reachable set; none if none is proven.
std::optional<Factors> aux_inner_factors(const Poly &R, const Prover &prover, double scale) {
    const Eigen::Index p = R.E.empty() ? 0 : Eigen::Index(R.E.front().size());
    Factors box{Eigen::VectorXd::Constant(p, -1.0), Eigen::VectorXd::Constant(p, 1.0)};
    for (Eigen::Index j = 0; j < p; ++j) {
        for (const double s : {1.0, -1.0}) {
            const std::optional<double> v = aux_bound(R, box, j, s, prover);
            if (!v) {
                return std::nullopt;
            }
            // the share of the proven width that is asked for
            const double other = s > 0 ? box.lo(j) : box.hi(j);
            (s > 0 ? box.hi : box.lo)(j) = scale > 0 ? other + scale * (*v - other) : *v;
        }
    }
    if (p == 0 || !aux_has_inner_point(R, box, prover)) {
        return std::nullopt;
    }
    return box;
}

/// The states (the first n rows) of the dependent part of R over the box, as a polynomial zonotope.
Set aux_inner_set(const Poly &R, const Factors &box, const std::vector<int64_t> &ids, int64_t n,
                  const Tensor &like) {
    const Eigen::MatrixXd G = R.G.topRows(n).transpose();
    const PolyZonotope pz(priv_tensor_of(like, R.c.head(n)).squeeze(-1), priv_tensor_of(like, G),
                          priv_tensor_of(like, Eigen::MatrixXd(0, n)), R.E, ids);
    // the factors that the constructor kept, each on its side of the box
    std::vector<int64_t> kept;
    std::vector<double> lo;
    std::vector<double> hi;
    for (std::size_t f = 0; f < ids.size(); ++f) {
        if (std::find(pz.ids().begin(), pz.ids().end(), ids[f]) != pz.ids().end()) {
            kept.push_back(ids[f]);
            lo.push_back(box.lo(Eigen::Index(f)));
            hi.push_back(box.hi(Eigen::Index(f)));
        }
    }
    if (kept.empty()) {
        return pz;
    }
    const int64_t size = std::ssize(kept);
    return pz.get_subset(kept,
                         Interval(Tensor::like(like, lo, {size}), Tensor::like(like, hi, {size})));
}


// The extended system -----------------------------------------------------------------------------

/// The inputs: u = center + G b, b the factors that the state carries; G (m, k), k 0 or m.
struct Inputs {
    Eigen::VectorXd center;
    Eigen::MatrixXd G;
    int parts; ///< the parts of the horizon with an input of their own
};

/// The inputs of the problem: refused unless the input set is a point or a parallelotope.
Inputs aux_inputs(const NonlinearSys &sys, const ReachProblem<Polytope> &problem, int changes) {
    const int64_t m = sys.input_dim();
    Inputs u{Eigen::VectorXd::Zero(m), Eigen::MatrixXd(m, 0), 1};
    if (!problem.input_set) {
        return u;
    }
    u.center = priv_matrix_of(problem.input_set->center());
    const Eigen::MatrixXd rows = problem.input_set->generators().size(0) > 0
                                     ? priv_matrix_of(problem.input_set->generators())
                                     : Eigen::MatrixXd(0, m);
    // the generators that are not zero
    std::vector<Eigen::Index> used;
    for (Eigen::Index k = 0; k < rows.rows(); ++k) {
        if (rows.row(k).cwiseAbs().maxCoeff() > 0.0) {
            used.push_back(k);
        }
    }
    if (used.empty()) {
        return u;
    }
    Eigen::MatrixXd G(m, Eigen::Index(used.size()));
    for (std::size_t k = 0; k < used.size(); ++k) {
        G.col(Eigen::Index(k)) = rows.row(used[k]).transpose();
    }
    if (G.cols() != m || !Eigen::FullPivLU<Eigen::MatrixXd>(G).isInvertible()) {
        CORA_FAIL(Error::not_supported, "the input set of inner_scaling must be a point or a "
                                        "parallelotope of full dimension (m generators)");
    }
    u.G = G;
    u.parts = changes + 1;
    return u;
}

/// The system of the states and the input factors in the part `part` of the horizon.
NonlinearSys aux_extended(const NonlinearSys &sys, const Inputs &u, int part) {
    const std::vector<Expr> &f = sys.expressions();
    const Eigen::Index n = sys.dim();
    const Eigen::Index m = sys.input_dim();
    const Eigen::Index k = u.G.cols();
    const Eigen::Index size = n + k * u.parts;
    const auto field = [&](const std::vector<Expr> &z) {
        std::vector<Expr> values(z.begin(), z.begin() + std::ptrdiff_t(n));
        for (Eigen::Index i = 0; i < m; ++i) {
            Expr input(u.center(i));
            for (Eigen::Index j = 0; j < k; ++j) {
                input = input + Expr(u.G(i, j)) * z[std::size_t(n + part * k + j)];
            }
            values.push_back(input);
        }
        std::vector<Expr> out = tensor::substitute(f, values);
        out.resize(std::size_t(size), Expr(0.0));
        return out;
    };
    return {field, size};
}

/// The polynomial sets at the step times of the outer approximation from X0.
std::vector<PolyZonotope> aux_outer(const NonlinearSys &sys, const Inputs &u,
                                    const ReachProblem<Polytope> &problem, const PolyZonotope &X0,
                                    const InnerScaling &alg) {
    const int steps = priv_num_steps(problem.t_final, alg.time_step);
    if (steps % u.parts != 0) {
        CORA_FAIL(Error::wrong_value, "the " + std::to_string(steps) +
                                          " steps must split into inp_changes + 1 equal parts");
    }
    // one reach per part, each from the set at the end of the part before
    std::vector<PolyZonotope> sets = {X0};
    for (int part = 0; part < u.parts; ++part) {
        const NonlinearSys extended = aux_extended(sys, u, part);
        const ReachProblem<PolyZonotope> piece{.initial_set = sets.back(),
                                               .t_final = problem.t_final / double(u.parts)};
        const ReachSet<PolyZonotope> R = priv_outer_reach(extended, piece, alg);
        sets.insert(sets.end(), R.time_point.begin() + 1, R.time_point.end());
    }
    return sets;
}

/// The polynomial zonotope of the parallelotope X and of the input factors, one factor each.
PolyZonotope aux_start(const Parallelotope &X, const Inputs &u, const Tensor &like) {
    const Eigen::Index n = X.c.size();
    const Eigen::Index size = n + u.G.cols() * u.parts;
    Eigen::VectorXd c = Eigen::VectorXd::Zero(size);
    c.head(n) = X.c;
    Eigen::MatrixXd G = Eigen::MatrixXd::Identity(size, size);
    G.topLeftCorner(n, n) = X.G;
    Exponents E;
    for (Eigen::Index k = 0; k < size; ++k) {
        std::vector<int> row(std::size_t(size), 0);
        row[std::size_t(k)] = 1;
        E.push_back(row);
    }
    const Eigen::MatrixXd rows = G.transpose();
    return {priv_tensor_of(like, c).squeeze(-1), priv_tensor_of(like, rows),
            priv_tensor_of(like, Eigen::MatrixXd(0, size)), E,
            PolyZonotope::fresh_ids(int64_t(size))};
}

/// The steps between two inner sets.
int aux_spacing(double time_step_inner, double time_step, int steps) {
    if (time_step_inner == 0) {
        return steps;
    }
    const double ratio = time_step_inner / time_step;
    const int spacing = int(std::llround(ratio));
    if (spacing < 1 || !within_tol(ratio, double(spacing))) {
        CORA_FAIL(Error::wrong_value, "time_step_inner must be a multiple of time_step");
    }
    return spacing;
}


// The run -----------------------------------------------------------------------------------------

/// The run of the algorithm.
ReachSet<Set> aux_run(const InnerScaling &self, const NonlinearSys &sys,
                      const ReachProblem<Polytope> &problem) {
    // 1. the step whose steps reach t_final, the initial set and the inputs
    const InnerScaling alg = on_horizon(self, problem.t_final);
    const Parallelotope X = priv_parallelotope(*problem.initial_set, sys.dim());
    const Tensor like = problem.initial_set->constraints().b;
    const Inputs u = aux_inputs(sys, problem, alg.inp_changes);
    // 2. the outer approximation of states and input factors, which keeps their dependency
    const PolyZonotope X0 = aux_start(X, u, like);
    const std::vector<PolyZonotope> outer = aux_outer(sys, u, problem, X0, alg);
    // 3. the steps between two inner sets
    const int steps = int(outer.size()) - 1;
    const int spacing = aux_spacing(alg.time_step_inner, alg.time_step, steps);
    // 4. per selected step time, the box of factors proven to be inside
    ReachSet<Set> R;
    R.time_step = double(spacing) * alg.time_step;
    R.time_point.emplace_back(*problem.initial_set);
    R.outer_time_point.push_back(X.zonotope(like));
    const Prover prover{like, alg.contractor, alg.iterations, alg.splits};
    for (int k = spacing; k <= steps; k += spacing) {
        // the factors of the initial set and the inputs only, both parts reduced
        const Poly P = aux_box_independent(aux_reduce_dependent(
            aux_initial_factors(outer[std::size_t(k)], X0.ids()), alg.order_inner));
        const std::optional<Factors> box = aux_inner_factors(P, prover, alg.scale_fac);
        R.time_point.emplace_back(box ? aux_inner_set(P, *box, X0.ids(), sys.dim(), like)
                                      : Set(EmptySet(sys.dim())));
        const Zonotope Z = outer[std::size_t(k)].zonotope();
        const Eigen::MatrixXd c = priv_matrix_of(Z.center());
        const Eigen::MatrixXd G = priv_matrix_of(Z.generators());
        R.outer_time_point.emplace_back(priv_tensor_of(like, c.topRows(sys.dim())).squeeze(-1),
                                        priv_tensor_of(like, G.leftCols(sys.dim())));
    }
    return R;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void InnerScaling::check(const NonlinearSys &sys, const ReachProblem<Polytope> &problem) const {
    // 1. the horizon holds a step
    if (!(problem.t_final >= time_step)) {
        CORA_FAIL(Error::wrong_value,
                  "t_final must be at least one time_step, got " + std::to_string(problem.t_final));
    }
    // 2. the initial set is a parallelotope and the inputs fit
    priv_parallelotope(*problem.initial_set, sys.dim());
    sys.validate_inputs(problem.input_set);
}

ReachSet<Set> InnerScaling::run(const NonlinearSys &sys,
                                const ReachProblem<Polytope> &problem) const {
    // 1. the inner and outer sets
    return aux_run(*this, sys, problem);
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
