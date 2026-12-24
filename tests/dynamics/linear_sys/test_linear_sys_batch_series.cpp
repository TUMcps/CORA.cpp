// test_linear_sys_batch_series - the series of a step for a batch against the single systems
//
// e^{A dt}, the correction matrices and the solution of the input for batches whose members need
// other halvings, orders and stops: stiff and slow, nilpotent, zero, without an input, with a
// constant one only. Every member has the values of the series of its single system on the host: on
// lean bit for bit, on the other backends within rounding. A member without an enclosure is marked,
// the others keep their values.

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/linearSys/reach_standard_sound

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_batch_series.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "dynamics/linear_sys/private/priv_verify_exp_ball.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using Vec = std::vector<double>;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The members -------------------------------------------------------------------------------------

/// A system of a batch: A (n, n), the constant input u0 (n) and the generators M (n, p).
struct Member {
    Vec A, u0, M;
};

/// The series of a member on the host.
struct Host {
    Vec s;
    std::optional<VerifyExpBall> ball;
    std::optional<VerifyCorrection> F, G;
    std::optional<VerifyInputSolution> input;
};

/// Whether every entry is zero.
bool aux_zero(const Vec &v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return x == 0; });
}

Host aux_host(const Member &m, int64_t n, int64_t p, double dt) {
    Host h;
    h.s = priv_verify_balance_scales(m.A, n);
    VerifyPowers powers(m.A, n);
    h.ball = priv_verify_exp_ball(Tensor::from_data(m.A, {n, n}), h.s, dt);
    h.F = priv_verify_correction_state(powers, h.s, dt);
    h.G = priv_verify_correction_input(powers, h.s, dt);
    // without an input the solution is zero, whatever the series does
    if (aux_zero(m.u0) && aux_zero(m.M)) {
        h.input = VerifyInputSolution{Vec(n, 0.0), Vec(n, 0.0), {}, Vec(n * p, 0.0), Vec(n, 0.0)};
    } else {
        h.input = priv_verify_input_solution(powers, h.s, dt, m.u0, m.M, p, true);
    }
    return h;
}

/// Normally distributed numbers.
Vec aux_normal(Rng &rng, int64_t count) { return rng.normal(std::size_t(count), 1.0); }

/// The members in turn: A of norms from 1e-3 to 30, strictly triangular or zero; with a varying and
/// a constant input, with one of them or with none.
std::vector<Member> aux_members(Rng &rng, int64_t n, int64_t p, int count) {
    const double sizes[] = {1.0, 1e-3, 30.0, 0.0, 6.0, 0.1};
    std::vector<Member> out;
    for (int k = 0; k < count; ++k) {
        Member m{aux_normal(rng, n * n), aux_normal(rng, n), aux_normal(rng, n * p)};
        for (std::size_t e = 0; e < m.A.size(); ++e) {
            const bool drop = k % 5 == 4 && int64_t(e) / n >= int64_t(e) % n;
            m.A[e] = drop ? 0.0 : m.A[e] * sizes[k % 6] / std::sqrt(double(n));
        }
        if (k % 4 == 1 || k % 4 == 3) {
            m.u0.assign(m.u0.size(), 0.0);
        }
        if (k % 4 == 2 || k % 4 == 3) {
            m.M.assign(m.M.size(), 0.0);
        }
        out.push_back(std::move(m));
    }
    return out;
}


// The comparison ----------------------------------------------------------------------------------

/// Compares the values of a member, exactly or to a relative error, and counts them.
struct Compare {
    double tol;
    int64_t values = 0;

    void operator()(const Tensor &batch, std::size_t member, const Vec &expected,
                    const std::string &what) {
        const Vec all = batch.data();
        const std::size_t len = expected.size();
        double size = 1e-300, worst = 0;
        bool same = true; // also where both overflowed
        for (std::size_t e = 0; e < len; ++e) {
            const double x = all.at(member * len + e), y = expected[e];
            if (x == y || (!std::isfinite(x) && !std::isfinite(y))) {
                continue;
            }
            same = false;
            size = std::max(size, std::abs(y));
            worst = std::isfinite(x) && std::isfinite(y) ? std::max(worst, std::abs(x - y)) : 1e300;
        }
        values += int64_t(len);
        check(same || worst <= tol * size, what + ": off by " + std::to_string(worst / size));
    }
};

/// The tensors of the members, (count, n, n) and (count, n, 1 + p), or without a batch axis.
struct Batch {
    Tensor A, u;

    Batch(const std::vector<Member> &members, int64_t n, int64_t p, bool single) {
        Vec a, w;
        for (const Member &m : members) {
            a.insert(a.end(), m.A.begin(), m.A.end());
            for (int64_t i = 0; i < n; ++i) {
                w.push_back(m.u0[std::size_t(i)]);
                w.insert(w.end(), m.M.begin() + i * p, m.M.begin() + (i + 1) * p);
            }
        }
        const auto count = int64_t(members.size());
        A = Tensor::from_data(a, single ? Shape{n, n} : Shape{count, n, n});
        u = Tensor::from_data(w, single ? Shape{n, 1 + p} : Shape{count, n, 1 + p});
    }
};

/// The series of the batch.
struct Series {
    Tensor s;
    BatchBall ball;
    BatchCorrection F, G;
    BatchInput input;
};

Series aux_series(const Batch &b, double dt) {
    Series out;
    out.s = priv_batch_scales(b.A);
    BatchPowers powers(b.A);
    out.ball = priv_batch_exp_ball(b.A, out.s, dt);
    out.F = priv_batch_correction_state(powers, out.s, dt);
    out.G = priv_batch_correction_input(powers, out.s, dt);
    out.input = priv_batch_input_solution(powers, out.s, dt, b.u);
    return out;
}

/// The orders V_i of a member; those past its own are zero.
void aux_check_orders(const std::vector<Tensor> &V, std::size_t k, const std::vector<Vec> &expected,
                      std::size_t len, Compare &equal, const std::string &what) {
    check(V.size() >= expected.size(), what + ": every order of the member");
    for (std::size_t i = 0; i < V.size(); ++i) {
        equal(V[i], k, i < expected.size() ? expected[i] : Vec(len, 0.0),
              what + " V" + std::to_string(i));
    }
}

/// Member k of the batch against its single system.
void aux_check_member(const Series &mine, std::size_t k, const Host &h, std::size_t len,
                      Compare &equal, const std::string &what) {
    equal(mine.s, k, h.s, what + " scales");
    auto marked = [&](const Tensor &failed, bool none, const std::string &name) {
        check((failed.data()[k] != 0) == none, what + " " + name + ": marked or not");
        return !none;
    };
    if (marked(mine.ball.failed, !h.ball, "ball")) {
        equal(mine.ball.D, k, h.ball->D.data(), what + " D");
        // the radius grows with the squarings of a D rounded in another way
        Compare radius{equal.tol * 1e3};
        radius(mine.ball.r, k, {h.ball->r}, what + " r");
    }
    if (marked(mine.F.failed, !h.F, "F")) {
        equal(mine.F.inf, k, h.F->inf, what + " F inf");
        equal(mine.F.sup, k, h.F->sup, what + " F sup");
    }
    if (marked(mine.G.failed, !h.G, "G")) {
        equal(mine.G.inf, k, h.G->inf, what + " G inf");
        equal(mine.G.sup, k, h.G->sup, what + " G sup");
    }
    if (marked(mine.input.failed, !h.input, "input")) {
        equal(mine.input.w_lo, k, h.input->w_lo, what + " w_lo");
        equal(mine.input.w_hi, k, h.input->w_hi, what + " w_hi");
        equal(mine.input.rho, k, h.input->rho, what + " rho");
        aux_check_orders(mine.input.V, k, h.input->V, len, equal, what);
    }
}


// The cases ---------------------------------------------------------------------------------------

/// What the members of the batches needed.
struct Needed {
    std::set<std::size_t> input_orders;
    std::set<int> corrections;
    int64_t failed = 0, solved = 0;
};

/// The batch and each of its members alone against the host.
void batch_against_members(const std::vector<Member> &members, int64_t n, int64_t p, double dt,
                           Compare &equal, Needed &needed, const std::string &what) {
    const Series all = aux_series(Batch(members, n, p, false), dt);
    for (std::size_t k = 0; k < members.size(); ++k) {
        const Host h = aux_host(members[k], n, p, dt);
        const std::string at = what + " member " + std::to_string(k);
        aux_check_member(all, k, h, std::size_t(n * p), equal, at);
        aux_check_member(aux_series(Batch({members[k]}, n, p, true), dt), 0, h, std::size_t(n * p),
                         equal, at + " alone");
        // what it needed
        needed.failed += h.ball && h.F && h.G && h.input ? 0 : 1;
        if (h.F && h.input) {
            ++needed.solved;
            needed.corrections.insert(h.F->order);
            needed.input_orders.insert(h.input->V.size());
        }
    }
}

/// Batches of random members, among them ones of an overflow and of a step that is too large.
void random_batches(const std::string &b) {
    Rng rng(5);
    // a sum in another order: the terms of a large norm cancel
    Compare equal{b == "lean" ? 0.0 : 1e-9};
    Needed needed;
    for (int round = 0; round < 8; ++round) {
        const int64_t n = 1 + round % 5, p = 1 + round % 3;
        std::vector<Member> members = aux_members(rng, n, p, 13);
        if (round % 2 == 1) {
            // a member without an enclosure between the others
            for (double &x : members[5].A) {
                x = 1e200;
            }
        }
        batch_against_members(members, n, p, round % 4 == 2 ? 0.5 : 0.05, equal, needed,
                              b + " round " + std::to_string(round));
    }
    check(needed.failed >= 4 && needed.solved > 60 && needed.corrections.size() > 4 &&
              needed.input_orders.size() > 4,
          b + ": members with other orders, and some without an enclosure");
    std::cout << b << ": " << equal.values << " values, " << needed.solved << " members of "
              << needed.corrections.size() << " orders of F and " << needed.input_orders.size()
              << " of the input, " << needed.failed << " without an enclosure\n";
}

/// Several batch axes: the systems (2, 1), the inputs (3).
void batch_axes_broadcast(const std::string &b) {
    Rng rng(7);
    const Tensor A = Tensor::from_data(aux_normal(rng, 18), {2, 1, 3, 3});
    const Tensor u = Tensor::from_data(aux_normal(rng, 18), {3, 3, 2});
    const Tensor s = priv_batch_scales(A);
    BatchPowers powers(A);
    const BatchInput all = priv_batch_input_solution(powers, s, 0.1, u);
    check(all.w_lo.shape() == Shape({2, 3, 3, 1}) && all.V[0].shape() == Shape({2, 3, 3, 1}),
          b + ": the axes broadcast");
    for (int64_t i = 0; i < 2; ++i) {
        for (int64_t j = 0; j < 3; ++j) {
            const Tensor one = A.take({i}, 0).reshape({3, 3});
            BatchPowers own(one);
            const BatchInput mine = priv_batch_input_solution(own, priv_batch_scales(one), 0.1,
                                                              u.take({j}, 0).reshape({3, 2}));
            const Tensor theirs = all.w_hi.take({i}, 0).take({j}, 1).reshape({3, 1});
            check(test::close(mine.w_hi, theirs, b == "lean" ? 0.0 : 1e-13),
                  b + ": a member of two batch axes");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const auto run = [](const std::string &b) {
        random_batches(b);
        batch_axes_broadcast(b);
    };
    {
        const BackendScope lean("lean");
        run("lean");
    }
    test::for_each_backend(run);
    return test::finish("linear_sys batch_series");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
