// test_linear_sys_batch_step - the steps of "standard" for a batch against the single systems
//
// The sets of BatchStepper for every member of a batch, and for the member alone, against those of
// the host steps (priv_standard_sound_step): on lean bit for bit, on the other backends within
// rounding. The members need other halvings, orders and stops, other curvatures and weights; their
// inputs have generators along an axis in all, some or no steps, generators whose squares vanish,
// ones of equal metric, or none. A generator that left is a zero in the batch and does not count in
// the reduction. A member without an enclosure is named.

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/linearSys/reach_standard_sound

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_batch_series.h"
#include "dynamics/linear_sys/private/priv_batch_step.h"
#include "dynamics/linear_sys/private/priv_reach_standard_sound.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using cora::sets::Zonotope;
using test::check;
using Vec = std::vector<double>;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The members -------------------------------------------------------------------------------------

/// A system of a batch: A (n, n), the initial set with rows G (m, n), the input with rows M (p, n).
struct Member {
    std::string name;
    Vec A, c, G, u0, M;
};

/// The sizes and the options of a batch.
struct Setup {
    int64_t n, m, p;
    double dt, t_final;
    int steps, order;
    alg::Curvature curvature = alg::Curvature::automatic;
};

/// The transpose of the row-major (rows, cols) matrix.
Vec aux_transposed(const Vec &M, int64_t rows, int64_t cols) {
    Vec out(M.size());
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            out[std::size_t(j * rows + i)] = M[std::size_t(i * cols + j)];
        }
    }
    return out;
}

/// The identity (n, n) times a.
Vec aux_diagonal(int64_t n, double a) {
    Vec out(std::size_t(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        out[std::size_t(i * n + i)] = a;
    }
    return out;
}

/// What the runs of the host met.
struct Seen {
    int64_t steps = 0, weighted = 0, joined = 0, reduced = 0;
    int64_t values = 0;
};

/// The sets of the member's steps on the host.
std::vector<StandardSoundSets> aux_host(const Member &member, const Setup &o, Seen &seen) {
    VerifyZonoSystem S;
    S.A = Tensor::from_data(member.A, {o.n, o.n});
    S.x0 = member.c;
    S.G0 = aux_transposed(member.G, o.m, o.n);
    S.B = S.C = aux_diagonal(o.n, 1.0);
    S.uc = member.u0;
    S.GU = aux_transposed(member.M, o.p, o.n);
    S.n = S.k = S.q = o.n;
    S.m = o.m;
    S.p = o.p;
    VerifyZonotopeStepper stepper(S, o.curvature);
    priv_verify_attach_weight(stepper, o.t_final);
    seen.weighted += stepper.weight().P.empty() ? 0 : 1;
    const VerifyZonoStepCache *L = stepper.level(o.dt, true);
    if (L == nullptr) {
        return {};
    }
    // the steps, and what became of the generators
    const int64_t count = priv_standard_sound_count(o.order, o.n);
    VerifyZonoState state = stepper.initial_state();
    std::vector<StandardSoundSets> out;
    for (int k = 0; k < o.steps; ++k) {
        const std::size_t before = state.P.size();
        out.push_back(priv_standard_sound_step(stepper, *L, count, state).value());
        const std::size_t with = out.back().point.G.size() - std::size_t(o.m);
        seen.joined += with < before + std::size_t(o.p) ? 1 : 0;
        seen.reduced += state.P.size() < with ? 1 : 0;
        ++seen.steps;
    }
    return out;
}


// The comparison ----------------------------------------------------------------------------------

/// The rows of G that are not zero.
Vec aux_nonzero_rows(const Vec &G, std::size_t n) {
    Vec out;
    for (std::size_t g = 0; g < G.size(); g += n) {
        const auto row = G.begin() + std::ptrdiff_t(g);
        if (std::any_of(row, row + std::ptrdiff_t(n), [](double x) { return x != 0; })) {
            out.insert(out.end(), row, row + std::ptrdiff_t(n));
        }
    }
    return out;
}

/// Member k of a set of the batch against the host's: the center, the generators that are not zero
/// in their order, and the box.
void aux_check_set(const Zonotope &batch, std::size_t k, const VerifyZono &host, double tol,
                   const std::string &what, Seen &seen) {
    const std::size_t n = host.c.size();
    const Vec centers = batch.center().data(), all = batch.generators().data();
    const std::size_t entries = std::size_t(batch.generators().size(-2)) * n;
    const auto from = all.begin() + std::ptrdiff_t(k * entries);
    Vec mine(centers.begin() + std::ptrdiff_t(k * n), centers.begin() + std::ptrdiff_t(k * n + n));
    const Vec rows = aux_nonzero_rows(Vec(from, from + std::ptrdiff_t(entries - n * n)), n);
    mine.insert(mine.end(), rows.begin(), rows.end());
    Vec theirs = host.c, flat;
    for (const Vec &g : host.G) {
        flat.insert(flat.end(), g.begin(), g.end());
    }
    const Vec others = aux_nonzero_rows(flat, n);
    theirs.insert(theirs.end(), others.begin(), others.end());
    // the box: the diagonal of the last n generators
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            mine.push_back(from[std::ptrdiff_t(entries - n * n + i * n + j)]);
            theirs.push_back(i == j ? host.r[i] : 0.0);
        }
    }
    check(mine.size() == theirs.size(), what + ": the number of generators");
    double worst = 0;
    for (std::size_t e = 0; e < mine.size() && e < theirs.size(); ++e) {
        const double size = tol * std::max(1.0, std::abs(theirs[e]));
        worst = std::max(worst, std::abs(mine[e] - theirs[e]) - size);
        worst = std::isfinite(mine[e]) ? worst : 1e300;
    }
    check(worst <= 0, what + ": off by " + std::to_string(worst));
    seen.values += int64_t(mine.size());
}

/// The stepper of the members, as a batch or as the one system.
BatchStepper aux_stepper(const std::vector<Member> &members, const Setup &o, bool batch) {
    auto stacked = [&](Vec Member::*part, Shape shape) {
        Vec all;
        for (const Member &m : members) {
            all.insert(all.end(), (m.*part).begin(), (m.*part).end());
        }
        const Tensor t = Tensor::from_data(all, [&] {
            Shape with{int64_t(members.size())};
            for (const int64_t d : shape) {
                with.push_back(d);
            }
            return with;
        }());
        return batch ? t : t.reshape(shape);
    };
    return BatchStepper({stacked(&Member::A, {o.n, o.n}), stacked(&Member::c, {o.n}),
                         stacked(&Member::G, {o.m, o.n}), stacked(&Member::u0, {o.n}),
                         stacked(&Member::M, {o.p, o.n})},
                        o.dt, o.curvature, priv_standard_sound_count(o.order, o.n));
}

/// The members as a batch, and each alone, against the host.
void batch_against_members(const std::vector<Member> &members, const Setup &o, double tol,
                           const std::string &what, Seen &seen) {
    std::vector<std::vector<StandardSoundSets>> host;
    host.reserve(members.size());
    for (const Member &m : members) {
        host.push_back(aux_host(m, o, seen));
    }
    // the steps of `count` members from `first` on
    auto compare = [&](BatchStepper stepper, std::size_t first, std::size_t count,
                       const std::string &how) {
        stepper.find_weights(o.t_final);
        check(!priv_batch_any(stepper.failed()), what + how + ": every member has an enclosure");
        for (int k = 0; k < o.steps; ++k) {
            const BatchStepSets sets = stepper.next();
            check(priv_batch_not_finite(sets).empty(), what + how + ": finite");
            for (std::size_t i = 0; i < count; ++i) {
                const std::string at =
                    what + how + ", " + members[first + i].name + ", step " + std::to_string(k);
                const StandardSoundSets &theirs = host[first + i][std::size_t(k)];
                aux_check_set(sets.interval, i, theirs.interval, tol, at + " over", seen);
                aux_check_set(sets.point, i, theirs.point, tol, at + " end", seen);
            }
        }
    };
    compare(aux_stepper(members, o, true), 0, members.size(), "");
    for (std::size_t i = 0; i < members.size(); ++i) {
        compare(aux_stepper({members[i]}, o, false), i, 1, " alone");
    }
}


// The cases ---------------------------------------------------------------------------------------

/// Members of three states, two generators and three input generators that differ in all choices.
std::vector<Member> aux_members(Rng &rng) {
    auto draw = [&](std::size_t count, double scale) { return rng.normal(count, scale); };
    auto shifted = [&](double scale, double shift) {
        Vec A = draw(9, scale);
        for (std::size_t i = 0; i < 3; ++i) {
            A[4 * i] -= shift;
        }
        return A;
    };
    const Vec axes{0.1, 0, 0, 0, 0.2, 0, 0, 0, 0.3}, zero(3, 0.0), none(9, 0.0);
    std::vector<Member> out;
    auto add = [&](const std::string &name, const Vec &A, const Vec &u0, const Vec &M) {
        out.push_back({name, A, draw(3, 1.0), draw(6, 0.1), u0, M});
    };
    add("dense", shifted(0.5, 1.0), draw(3, 0.2), draw(9, 0.1));
    add("fast", shifted(20.0, 40.0), zero, draw(9, 0.1));
    add("slow", shifted(1e-4, 0.0), draw(3, 0.2), draw(9, 0.1));
    // along an axis in every step, in the first only, in some generators only
    add("diagonal", {-1, 0, 0, 0, -2, 0, 0, 0, 0.5}, draw(3, 0.2), axes);
    add("turning", {-0.1, 1, 0, -1, -0.1, 0, 0, 0, -1}, zero, axes);
    add("chain", {0, 1, 0, 0, 0, 1, 0, 0, 0}, zero, axes);
    // without an input, a constant one only, ones of equal metric, ones whose squares vanish
    add("free", shifted(0.5, 0.5), zero, none);
    add("constant", shifted(0.5, 0.5), draw(3, 0.2), none);
    add("ties", none, zero, {0.1, 0.1, 0, 0, 0.1, 0.1, 0.1, 0, 0.1});
    add("vanishing", shifted(0.5, 0.5), zero, {1e-200, 2e-200, 0, 0.1, 0.1, 0, 0, 1e-180, 1e-180});
    // undamped over a long time: a weight with a growth
    add("oscillator", {0, 1, 0, -100, 0, 0, 0, 0, 0}, draw(3, 0.2), draw(9, 0.1));
    return out;
}

void members_choose_for_themselves(const std::string &b) {
    const double tol = b == "lean" ? 0.0 : 1e-9;
    Rng rng(11);
    Seen seen;
    for (const alg::Curvature curvature :
         {alg::Curvature::automatic, alg::Curvature::speed, alg::Curvature::matrix}) {
        for (const int order : {1, 3, 50}) {
            // the weights are tried from a growth of e^20 on
            Setup o{3, 2, 3, 0.05, order == 3 ? 40.0 : 1.0, 12, order, curvature};
            batch_against_members(aux_members(rng), o, tol,
                                  b + " order " + std::to_string(order) + " curvature " +
                                      std::to_string(int(curvature)),
                                  seen);
        }
    }
    check(seen.weighted > 6 && seen.joined > 100 && seen.reduced > 100,
          b + ": weights, generators in the box and reductions");
    std::cout << b << ": " << seen.values << " values, " << seen.steps << " host steps ("
              << seen.joined << " with generators that joined the box at once, " << seen.reduced
              << " reduced), " << seen.weighted << " weights\n";
}

/// Members whose series are refused take substeps, of other counts, next to members without: as
/// each one alone and as the host.
void refused_members_take_substeps(const std::string &b) {
    const double tol = b == "lean" ? 0.0 : 1e-9;
    for (const alg::Curvature curvature :
         {alg::Curvature::automatic, alg::Curvature::speed, alg::Curvature::matrix}) {
        Rng rng(13);
        Seen seen;
        std::vector<Member> members = aux_members(rng);
        // the norms of A dt are about 40, 80 and 600
        const std::vector<std::pair<std::size_t, double>> stiff{
            {0, 800.0}, {3, 1600.0}, {5, 800.0}, {7, 12000.0}, {8, 1600.0}};
        for (const auto &[at, size] : stiff) {
            for (std::size_t i = 0; i < 3; ++i) {
                members[at].A[4 * i] -= size;
            }
        }
        const Setup o{3, 2, 3, 0.05, 1.0, 4, 3, curvature};
        batch_against_members(members, o, tol,
                              b + " substeps, curvature " + std::to_string(int(curvature)), seen);
        check(seen.steps == int64_t(4 * members.size()), b + ": the host has every step");
    }
}

/// Zero generators leave first: a member keeps `count` of its own, whatever left in the others.
void zero_generators_do_not_count(const std::string &b) {
    // member 0 gets a generator along an axis and one that is not, member 1 the reverse
    const Tensor first = Tensor::from_data({1, 0, 3, 2, 5, 4, 0, 1}, {2, 2, 2});
    const Tensor second = Tensor::from_data({1, 7, 1, 8, 1, 6, 1, 9}, {2, 2, 2});
    BatchGenerators P;
    Tensor box = first.zeros_like({2, 1, 2});
    priv_batch_append(P, first, box);
    check(P.size() == 2 && test::close(box, Vec{1, 0, 0, 1}, 0), b + ": the axes join the box");
    priv_batch_append(P, second, box);
    priv_batch_limit(P, 3, box);
    // each member had three: none of them leaves
    check(P.size() == 3 && test::close(box, Vec{1, 0, 0, 1}, 0) &&
              test::close(P.rows, Vec{3, 2, 1, 7, 1, 8, 5, 4, 1, 6, 1, 9}, 0),
          b + ": the zeros leave before the others");
    // two of the three have the smallest metric, 1: the first of them leaves
    priv_batch_limit(P, 2, box);
    check(P.size() == 2 && test::close(box, Vec{2, 7, 1, 7}, 0) &&
              test::close(P.rows, Vec{3, 2, 1, 8, 5, 4, 1, 9}, 0),
          b + ": then those of smallest metric");
}

/// A member whose series does not stop is named, by every index of the batch.
void a_member_without_an_enclosure_is_named(const std::string &b) {
    Rng rng(3);
    std::vector<Member> members = aux_members(rng);
    members.resize(6);
    members[4].A.assign(9, 1e200);
    const Setup o{3, 2, 3, 0.05, 1.0, 1, 5};
    const BatchStepper stepper = aux_stepper(members, o, true);
    const Tensor &failed = stepper.failed();
    check(test::close(failed, Vec{0, 0, 0, 0, 1, 0}, 0) &&
              priv_batch_members(failed) == " (member 4 of the batch)",
          b + ": the member is named");
    check(priv_batch_members(failed.reshape({2, 3, 1, 1})) == " (member (1, 1) of the batch)",
          b + ": by both indices");
    check(priv_batch_members(1.0 - failed) == " (members 0, 1, 2, 3, 5 of the batch)" &&
              priv_batch_members(failed.ones_like({7, 1, 1})) ==
                  " (members 0, 1, 2, 3, 4, ... of the batch)" &&
              priv_batch_members(failed.ones_like({1, 1})).empty(),
          b + ": several, many, no batch");
}

/// The enclosures of the members next to a refused one are as without it.
void a_refused_member_leaves_the_others(const std::string &b) {
    Rng rng(5);
    const std::vector<double> good = rng.normal(8, 0.5), bad(4, 1e200);
    std::vector<double> A(good.begin(), good.begin() + 4);
    A.insert(A.end(), bad.begin(), bad.end());
    A.insert(A.end(), good.begin() + 4, good.end());
    const Tensor one = Tensor::from_data({1, 2}, {2}), G = Tensor::from_data({0.1, 0.2}, {1, 2});
    auto level = [&](const Tensor &matrices) {
        return priv_batch_level({matrices, one, G, one, G}, 0.1, alg::Curvature::automatic);
    };
    // with the refused member in the middle, and without
    const BatchLevel all = level(Tensor::from_data(A, {3, 2, 2}));
    const BatchLevel two = level(Tensor::from_data(good, {2, 2, 2}));
    check(test::close(all.failed, Vec{0, 1, 0}, 0) && test::close(two.failed, Vec{0, 0}, 0),
          b + ": one member is refused");
    auto same = [](const Tensor &with, const Tensor &without) {
        return test::close(with.take({0, 2}, 0), without.data(), 0);
    };
    check(same(all.ball.D, two.ball.D) && same(all.ball.r, two.ball.r) &&
              same(all.F.inf, two.F.inf) && same(all.G.sup, two.G.sup) &&
              same(all.input.w_lo, two.input.w_lo) && same(all.input.rho, two.input.rho) &&
              same(all.input.V.front(), two.input.V.front()),
          b + ": the enclosures of the others do not change");
}

/// One system, several sets and inputs: the axes broadcast.
void axes_broadcast(const std::string &b) {
    Rng rng(4);
    auto draw = [&](const Shape &shape) {
        return Tensor::from_data(rng.normal(std::size_t(shape.numel()), 0.3), shape);
    };
    const BatchStepSystem all{draw({2, 1, 2, 2}), draw({3, 2}), draw({2, 2}), draw({2, 1, 2}),
                              draw({3, 2, 2})};
    // the sets of the sixth step
    auto run = [](const BatchStepSystem &S) {
        BatchStepper stepper(S, 0.1, alg::Curvature::automatic, 4);
        BatchStepSets sets = stepper.next();
        for (int k = 0; k < 5; ++k) {
            sets = stepper.next();
        }
        return sets;
    };
    // of the whole batch, and of every member
    const BatchStepSets sets = run(all);
    check(sets.interval.center().shape() == Shape({2, 3, 2}), b + ": the shape of the batch");
    for (int64_t i = 0; i < 2; ++i) {
        for (int64_t j = 0; j < 3; ++j) {
            const BatchStepSets one =
                run({all.A.take({i}, 0).reshape({2, 2}), all.c.take({j}, 0).reshape({2}), all.G,
                     all.u0.take({i}, 0).reshape({2}), all.M.take({j}, 0).reshape({2, 2})});
            auto member = [&](const Tensor &t) { return t.take({i}, 0).take({j}, 1).data(); };
            const double tol = b == "lean" ? 0.0 : 1e-13;
            check(test::close(one.interval.center(), member(sets.interval.center()), tol) &&
                      test::close(one.interval.generators(), member(sets.interval.generators()),
                                  tol) &&
                      test::close(one.point.generators(), member(sets.point.generators()), tol),
                  b + ": a member of two axes");
        }
    }
}

/// An entry that is not finite is found in either set, with its member; finite entries whose sum
/// overflows are none.
void sets_that_are_not_finite(const std::string &b) {
    auto set = [](double x) {
        return Zonotope(Tensor({{1.0, 2.0}, {3.0, 4.0}}),
                        Tensor::from_data({1, 0, 0, 1, 1, 0, 0, x}, {2, 2, 2}));
    };
    const std::string text = "a set of the step is not finite (member 1 of the batch)";
    for (const double x : {std::nan(""), std::numeric_limits<double>::infinity()}) {
        check(priv_batch_not_finite({set(x), set(1.0)}) == text, b + ": the set over the step");
        check(priv_batch_not_finite({set(1.0), set(x)}) == text, b + ": the set at its end");
    }
    const double large = std::numeric_limits<double>::max();
    check(priv_batch_not_finite({set(large), set(large)}).empty(), b + ": large entries");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const auto run = [](const std::string &b) {
        members_choose_for_themselves(b);
        refused_members_take_substeps(b);
        zero_generators_do_not_count(b);
        a_member_without_an_enclosure_is_named(b);
        a_refused_member_leaves_the_others(b);
        axes_broadcast(b);
        sets_that_are_not_finite(b);
    };
    {
        const BackendScope lean("lean");
        run("lean");
    }
    test::for_each_backend(run);
    return test::finish("linear_sys batch_step");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
