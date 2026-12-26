// oracle_testing - what a test against the CORALean oracle shares
//
// Syntax:
//           if (!test::oracle::available()) return 0;
//           test::oracle::run("zonotope.supportFunc", [](test::oracle::Random &rnd) { ... });
//           test::oracle::check(Z.support_function(d), lean::Zonotope(Z).support_function(d));
//
// Passes:
//           run calls the body once per pass with the same random operands: "lean" (CORA.cpp on
//           the lean backend against the oracle at dtype nearest: bit for bit) and one per other
//           backend (the same body there against the same oracle answer, within tol: the backend
//           sanity check); $CORACPP_ORACLE_PASS (lean, eigen, torch) runs one pass only
//
// Results:
//           double, Tensor, the sets, bool, indices, pairs, Json; bools and counts exact in every
//           pass
//
// Tolerance:
//           the backend pass compares by within_tol; a body that needs another tolerance passes
//           run(op, body, Tolerance{tol, "reason"})
//
// Skip:
//           available() is false, with a note, unless CORACPP_ORACLE is set; run skips an op the
//           oracle does not serve (`lean::serves`), naming it once on stderr; serves(op) asks for
//           another op, nearest_is_strict() for a check that needs the strict order at nearest.
//           With CORACPP_REQUIRE_ORACLE (every CI job with the oracle) each skip is a failure
//
// Endless runs:
//           Watchdog guard("case") fails and ends the program where the case does not end
//
// See also: testing.h, cora/global/oracle/request.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/capsule.h"
#include "cora/global/oracle/con_poly_zono.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/fullspace.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/interval_matrix.h"
#include "cora/global/oracle/mat_zonotope.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "testing.h"

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace test::oracle {

namespace lean = cora::lean;

/// A tolerance of the backend pass other than the repository's, with the reason it is needed.
struct Tolerance {
    Tolerance(double value, const char *why) : tol(value), reason(why) {}
    double tol;
    const char *reason;
};

/// The pass of the running `run`: the backend's name, "lean" outside one; its op and tolerance.
inline std::string &pass() {
    static std::string name = "lean";
    return name;
}
inline std::string &op_name() {
    static std::string name;
    return name;
}
inline cora::Tol &tolerance() {
    static cora::Tol tol;
    return tol;
}

/// Whether CI demands the oracle: CORACPP_REQUIRE_ORACLE is set (and not 0). A skip is then a
/// failure.
inline bool required() {
    const char *value = std::getenv("CORACPP_REQUIRE_ORACLE");
    return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
}

/// Ends the test with a failure that names why the oracle is missing.
[[noreturn]] inline void missing(const std::string &reason) {
    std::cerr << "FAILED: CORACPP_REQUIRE_ORACLE is set, but " << reason << "\n";
    std::exit(1);
}

/// Whether the oracle is configured; says so on stderr when not. With CORACPP_REQUIRE_ORACLE a
/// missing or unreachable oracle fails the test instead.
inline bool available() {
    const bool ok = std::getenv("CORACPP_ORACLE") != nullptr;
    if (!ok) {
        if (required()) {
            missing("CORACPP_ORACLE is not set");
        }
        std::cerr << "skipped: set CORACPP_ORACLE\n";
    } else if (required()) {
        try {
            cora::lean::serves("ping");
        } catch (const std::exception &error) {
            missing(std::string("the oracle does not answer: ") + error.what());
        }
    }
    return ok;
}

/// Says on stderr that a check is skipped, once per reason: an older oracle is still a valid one,
/// its tests skip what it lacks (with CORACPP_REQUIRE_ORACLE, that is a failure).
inline void skipped(const std::string &reason) {
    if (required()) {
        missing(reason);
    }
    static std::set<std::string> said;
    if (said.insert(reason).second) {
        std::cerr << "skipped: " << reason << "\n";
    }
}

/// Whether the oracle serves `op`; names an op it does not serve once.
inline bool serves(const std::string &op) {
    const bool ok = cora::lean::serves(op);
    if (!ok) {
        skipped("the oracle does not serve " + op);
    }
    return ok;
}

/// Whether the oracle at nearest compares strictly by the machine's order, so that an interval is
/// not below itself; the checks of degenerate cases are skipped without it.
inline bool nearest_is_strict() {
    static const bool strict = [] {
        const cora::lean::DTypeScope dtype("nearest");
        const cora::Tensor one = cora::Tensor::from_data({1.0}, {1, 1}), two = one + one;
        const cora::lean::Interval box(cora::sets::Interval(one.squeeze(-1), two.squeeze(-1)));
        return !box.lt(box);
    }();
    if (!strict) {
        skipped("the oracle's strict order at nearest has a margin (older oracle)");
    }
    return strict;
}

/// Random operands from a fixed seed: normal numbers, which are exact doubles, on the current
/// backend (so a lean-backend run computes with lean tensors).
class Random {
  public:
    explicit Random(uint64_t seed) : gen_(seed) {}

    double scalar() { return normal_(gen_); }

    /// A uniform number in [low, high).
    double uniform(double low, double high) {
        return low + (high - low) * std::uniform_real_distribution<double>()(gen_);
    }

    cora::Tensor matrix(int64_t rows, int64_t cols) {
        std::vector<double> data(rows * cols);
        for (double &x : data) {
            x = scalar();
        }
        return cora::Tensor::from_data(data, {rows, cols});
    }
    /// CORA's column (n, 1) of n numbers, for the dynamics and the internal arithmetic.
    cora::Tensor vector(int64_t n) { return matrix(n, 1); }

    /// A point (n) of n numbers, the column's numbers.
    cora::Tensor point(int64_t n) { return vector(n).squeeze(-1); }

    /// A direction (n), drawn as point(n).
    cora::Tensor direction(int64_t n) { return point(n); }

    /// A zonotope of the numbers of CORA's columns c (n, 1) and G (n, m): the center (n) and the
    /// generators (m, n), one per row.
    cora::sets::Zonotope zonotope(int64_t n, int64_t m) {
        const cora::Tensor c = vector(n), G = matrix(n, m);
        return {c.squeeze(-1), G.matrix_transpose()};
    }

    /// A constrained zonotope of n dimensions and m generators with p constraints [I B] x = b; b is
    /// the image of a factor vector inside the unit box, so the set is not empty.
    cora::sets::ConZonotope con_zonotope(int64_t n, int64_t m, int64_t p) {
        std::vector<double> A(p * m, 0.0), xi(m), b(p, 0.0);
        for (double &x : xi) {
            x = uniform(-0.5, 0.5);
        }
        for (int64_t i = 0; i < p; ++i) {
            A[i * m + i] = 1.0;
            b[i] = xi[i];
            for (int64_t j = p; j < m; ++j) {
                A[i * m + j] = 0.3 * scalar();
                b[i] += A[i * m + j] * xi[j];
            }
        }
        return {point(n), matrix(n, m).matrix_transpose(), cora::Tensor::from_data(A, {p, m}),
                cora::Tensor::from_data(b, {p})};
    }

    /// A matrix zonotope of rows x cols matrices with h generators.
    cora::sets::Zonotope mat_zonotope(int64_t rows, int64_t cols, int64_t h) {
        std::vector<double> data(h * rows * cols);
        for (double &x : data) {
            x = scalar();
        }
        return cora::sets::Zonotope::matrix(matrix(rows, cols),
                                            cora::Tensor::from_data(data, {h, rows, cols}));
    }

    /// A bundle of k zonotopes of n dimensions and m generators each, all containing one common
    /// point (the intersection is not empty).
    cora::sets::ZonoBundle zono_bundle(int64_t n, int64_t k, int64_t m) {
        const cora::Tensor x0 = vector(n);
        std::vector<cora::sets::Zonotope> members;
        for (int64_t i = 0; i < k; ++i) {
            const cora::Tensor G = matrix(n, m);
            std::vector<double> b(m);
            for (double &x : b) {
                x = uniform(-1, 1);
            }
            members.emplace_back((x0 - G.matmul(cora::Tensor::from_data(b, {m, 1}))).squeeze(-1),
                                 G.matrix_transpose());
        }
        return cora::sets::ZonoBundle(std::move(members));
    }

    /// A capsule of n dimensions: a center, a generator and a radius in [0.1, 1].
    cora::sets::Capsule capsule(int64_t n) {
        const cora::Tensor c = point(n), g = point(n);
        return {c, g, uniform(0.1, 1.0)};
    }

    /// An interval of n dimensions: a center and a radius in [0, 1].
    cora::sets::Interval box(int64_t n) {
        const cora::Tensor c = vector(n).squeeze(-1);
        std::vector<double> r(n);
        for (double &x : r) {
            x = uniform(0, 1);
        }
        const cora::Tensor rad = cora::Tensor::from_data(r, {n});
        return {c - rad, c + rad};
    }

    /// An interval matrix of rows x cols: a center and a radius in [0, 1] per entry.
    cora::sets::Interval box_matrix(int64_t rows, int64_t cols) {
        const cora::Tensor c = matrix(rows, cols);
        std::vector<double> r(rows * cols);
        for (double &x : r) {
            x = uniform(0, 1);
        }
        const cora::Tensor rad = cora::Tensor::from_data(r, {rows, cols});
        return cora::sets::Interval::matrix(c - rad, c + rad);
    }

  private:
    std::mt19937_64 gen_;
    std::normal_distribution<double> normal_;
};


// Runs that end ------------------------------------------------------------------------------

/// Fails and ends the program if it lives longer than `limit` seconds: for a case that ends in
/// milliseconds, at least a thousand times fewer, where an error would let it run for ever.
class Watchdog {
  public:
    explicit Watchdog(const std::string &what, int limit = 60)
        : thread_([this, what, limit] {
              std::unique_lock<std::mutex> lock(mutex_);
              if (!ended_.wait_for(lock, std::chrono::seconds(limit), [this] { return done_; })) {
                  std::cerr << "FAIL: " << what << ": does not end" << std::endl;
                  std::_Exit(1);
              }
          }) {}
    // the case ended in time
    ~Watchdog() {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            done_ = true;
        }
        ended_.notify_one();
        thread_.join();
    }
    Watchdog(const Watchdog &) = delete;
    Watchdog &operator=(const Watchdog &) = delete;

  private:
    std::mutex mutex_;
    std::condition_variable ended_;
    bool done_ = false;
    std::thread thread_; ///< started last: it reads the members above
};


// Reading results ---------------------------------------------------------------------------

namespace detail {

/// The bits of a double as text, so that a diff shows -0 and 1 ulp.
inline std::string bits(double x) {
    uint64_t u;
    std::memcpy(&u, &x, sizeof u);
    std::ostringstream out;
    out.precision(17);
    out << x << " (0x" << std::hex << u << ")";
    return out.str();
}

inline std::vector<double> values(const cora::Tensor &T) { return T.data(); }
inline std::vector<double> values(const cora::lean::Tensor &T) { return T.gather().data(); }

/// The shape of a result in the oracle's CORA layout: a point (n) of a set is the column (n, 1),
/// a scalar result () the 1 x 1 matrix (#163).
inline std::vector<int64_t> shape(const cora::Tensor &T) {
    if (T.ndim() == 0) {
        return {1, 1};
    }
    if (T.ndim() == 1) {
        return {T.shape()[0], 1};
    }
    return T.shape();
}
inline std::vector<int64_t> shape(const cora::lean::Tensor &T) { return {T.rows(), T.cols()}; }

inline std::string describe(const std::vector<int64_t> &s) {
    return std::to_string(s[0]) + "x" + std::to_string(s[1]);
}

} // namespace detail


// Comparisons ------------------------------------------------------------------------------

/// Whether two doubles agree in the running pass: the same bits on lean (so -0 differs from 0),
/// within_tol of the pass's tolerance on another backend (two NaN agree).
inline bool agree_value(double x, double y) {
    if (pass() == "lean") {
        // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): the bits are the point (NaN, -0)
        return std::memcmp(&x, &y, sizeof(double)) == 0;
    }
    return (std::isnan(x) && std::isnan(y)) || cora::within_tol(x, y, tolerance());
}

/// The shape and every double agree; the first difference is printed.
template <class A, class B>
bool agree(const std::string &what, const A &cora_result, const B &lean_result) {
    const std::vector<double> x = detail::values(cora_result), y = detail::values(lean_result);
    if (detail::shape(cora_result) != detail::shape(lean_result)) {
        std::cerr << "  " << what << ": shape " << detail::describe(detail::shape(cora_result))
                  << " in CORA.cpp, " << detail::describe(detail::shape(lean_result))
                  << " in the oracle\n";
        return false;
    }
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!agree_value(x[i], y[i])) {
            std::cerr << "  " << what << " [" << i << "]: " << detail::bits(x[i])
                      << " in CORA.cpp on " << pass() << ", " << detail::bits(y[i])
                      << " in the oracle\n";
            return false;
        }
    }
    return true;
}

/// Two numbers, as 1 x 1 tensors.
inline bool agree(const std::string &what, double a, double b) {
    return agree(what, cora::Tensor::from_data({a}, {1, 1}), cora::Tensor::from_data({b}, {1, 1}));
}

inline bool agree(const std::string &what, const cora::sets::Interval &a,
                  const cora::lean::Interval &b) {
    // an empty interval is CORA's bounds without columns (n, 0); CORA.cpp flags it in the mask
    if (a.is_empty() && a.elem_rank() == 1) {
        const cora::Tensor none = a.inf().zeros_like({a.dim(), 0});
        const bool inf = agree(what + ".inf", none, b.inf());
        return agree(what + ".sup", none, b.sup()) && inf;
    }
    const bool inf = agree(what + ".inf", a.inf(), b.inf()); // both are reported
    return agree(what + ".sup", a.sup(), b.sup()) && inf;
}

/// A whole space is its dimension: the same one.
inline bool agree(const std::string &what, const cora::sets::Fullspace &a,
                  const cora::lean::Fullspace &b) {
    if (a.dim() != b.dim()) {
        std::cerr << "  " << what << ": R^" << a.dim() << " in CORA.cpp, R^" << b.dim()
                  << " in the oracle\n";
    }
    return a.dim() == b.dim();
}

/// The nominal part of the oracle's set; its error interval is not compared (at nearest it is
/// empty).
inline bool agree(const std::string &what, const cora::sets::Zonotope &a,
                  const cora::lean::Zonotope &b) {
    // the oracle reports CORA's columns (n, 1) and (n, m); both parts are reported
    const bool center = agree(what + ".c", a.center().expand_dims(-1), b.center());
    return agree(what + ".G", a.generators().matrix_transpose(), b.generators()) && center;
}

/// Whether two identifier lists are one up to a renaming: the same length, and two positions have
/// equal identifiers in one list exactly if they have in the other (#436).
inline bool same_up_to_renaming(const std::vector<int64_t> &a, const std::vector<int64_t> &b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t j = i + 1; j < a.size(); ++j) {
            if ((a[i] == a[j]) != (b[i] == b[j])) {
                return false;
            }
        }
    }
    return true;
}

/// The oracle's polynomial zonotope against CORA.cpp's: c, G, GI in their order, then the
/// exponent columns and the identifiers, exactly (up to a renaming if `renamed`, for the operations
/// that draw new identifiers); the error interval is not compared.
inline bool agree(const std::string &what, const cora::sets::PolyZonotope &a,
                  const cora::lean::PolyZonotope &b, bool renamed = false) {
    const cora::sets::PolyZonotope other = b.gather();
    // CORA's columns, as the oracle reports them; all are reported
    bool same = agree(what + ".c", a.center().expand_dims(-1), other.center().expand_dims(-1));
    same = agree(what + ".G", a.generators().matrix_transpose(),
                 other.generators().matrix_transpose()) &&
           same;
    same = agree(what + ".GI", a.independent_generators().matrix_transpose(),
                 other.independent_generators().matrix_transpose()) &&
           same;
    if (a.exponents() != other.exponents()) {
        std::cerr << "  " << what << ": the exponent columns differ\n";
        same = false;
    }
    if (renamed ? !same_up_to_renaming(a.ids(), other.ids()) : a.ids() != other.ids()) {
        std::cerr << "  " << what << ": the identifiers differ\n";
        same = false;
    }
    return same;
}

/// The nominal part of the oracle's set (c, G and the equalities); its error intervals are not
/// compared.
inline bool agree(const std::string &what, const cora::sets::ConZonotope &a,
                  const cora::lean::ConZonotope &b) {
    const cora::sets::ConZonotope other = b.nominal();
    bool same =
        agree(what + ".c", a.c().expand_dims(-1), other.c().expand_dims(-1)); // all are reported
    same = agree(what + ".G", a.generators().matrix_transpose(),
                 other.generators().matrix_transpose()) &&
           same;
    same = agree(what + ".A", a.A(), other.A()) && same;
    return agree(what + ".b", a.b(), other.b()) && same;
}

/// The oracle's constrained polynomial zonotope against CORA.cpp's: c, G, GI, A, b in CORA's
/// columns and both exponent matrices, exactly; the identifiers are not compared (a reply has
/// none), nor the error interval and the slack (at nearest they are zero, gather() checks it).
inline bool agree(const std::string &what, const cora::sets::ConPolyZono &a,
                  const cora::lean::ConPolyZono &b) {
    const cora::sets::ConPolyZono o = b.gather();
    // all are reported
    bool same = agree(what + ".c", a.c().expand_dims(-1), o.c().expand_dims(-1));
    same =
        agree(what + ".G", a.generators().matrix_transpose(), o.generators().matrix_transpose()) &&
        same;
    same = agree(what + ".GI", a.independent_generators().matrix_transpose(),
                 o.independent_generators().matrix_transpose()) &&
           same;
    same = agree(what + ".A", a.A(), o.A()) && same;
    same = agree(what + ".b", a.b().expand_dims(-1), o.b().expand_dims(-1)) && same;
    if (a.exponents() != o.exponents() || a.constraint_exponents() != o.constraint_exponents()) {
        std::cerr << "  " << what << ": the exponents differ\n";
        same = false;
    }
    return same;
}

/// The nominal part of the oracle's matrix zonotope: the center and the generators in their order.
inline bool agree(const std::string &what, const cora::sets::Zonotope &a,
                  const cora::lean::MatZonotope &b) {
    const cora::sets::Zonotope other = b.gather().first;
    // both compared, so that both mismatches are reported
    const bool center = agree(what + ".C", a.center(), other.center());
    const bool generators = agree(what + ".G", a.generators(), other.generators());
    return center && generators;
}

/// The members of a bundle, one by one, and their number.
inline bool agree(const std::string &what, const cora::sets::ZonoBundle &a,
                  const cora::lean::ZonoBundle &b) {
    if (a.parallel_sets() != int64_t(b.zonotopes().size())) {
        std::cerr << "  " << what << ": " << a.parallel_sets() << " members in CORA.cpp, "
                  << b.zonotopes().size() << " in the oracle\n";
        return false;
    }
    bool ok = true;
    for (std::size_t i = 0; i < b.zonotopes().size(); ++i) {
        ok &= agree(what + "[" + std::to_string(i) + "]", a.zonotopes()[i], b.zonotopes()[i]);
    }
    return ok;
}


/// The nominal part of the oracle's polytope (its error intervals are not compared): the vertices,
/// or the rows and the equalities.
inline bool agree(const std::string &what, const cora::sets::Polytope &a,
                  const cora::lean::Polytope &b) {
    const cora::sets::Polytope other = b.nominal();
    if (a.is_h_rep() != other.is_h_rep()) {
        std::cerr << "  " << what << ": the form differs\n";
        return false;
    }
    if (!a.is_h_rep()) {
        return agree(what + ".V", a.V(), other.V());
    }
    // all four compared, so that every mismatch is reported
    const bool rows = agree(what + ".A", a.A(), other.A());
    const bool offsets = agree(what + ".b", a.b(), other.b());
    const bool equalities = agree(what + ".Ae", a.Ae(), other.Ae());
    const bool equality_offsets = agree(what + ".be", a.be(), other.be());
    return rows && offsets && equalities && equality_offsets;
}


/// The nominal part of the oracle's capsule: center, generator and radius; the error interval is
/// not compared (at nearest it is empty).
inline bool agree(const std::string &what, const cora::sets::Capsule &a,
                  const cora::lean::Capsule &b) {
    const cora::sets::Capsule other = b.nominal();
    // all three compared, so that every mismatch is reported
    const bool center = agree(what + ".c", a.c(), other.c());
    const bool generator = agree(what + ".g", a.generator(), other.generator());
    const bool radius = agree(what + ".r", a.r(), other.r());
    return center && generator && radius;
}

/// The two halves of a split.
template <class A, class B>
bool agree(const std::string &what, const std::pair<A, A> &a, const std::pair<B, B> &b) {
    const bool first = agree(what + ".1", a.first, b.first); // both are reported
    return agree(what + ".2", a.second, b.second) && first;
}

template <class A, class B>
bool agree(const std::string &what, const std::optional<A> &a, const std::optional<B> &b) {
    if (a.has_value() != b.has_value()) {
        std::cerr << "  " << what << ": " << (a ? "a result" : "none") << " in CORA.cpp, "
                  << (b ? "a result" : "none") << " in the oracle\n";
        return false;
    }
    return !a || agree(what, *a, *b);
}

inline bool agree(const std::string &what, bool a, bool b) {
    if (a != b) {
        std::cerr << "  " << what << ": " << a << " in CORA.cpp, " << b << " in the oracle\n";
    }
    return a == b;
}

/// Two replies in wire form (signals, intervals): the same values in the same members.
inline bool agree(const std::string &what, const cora::Json &a, const cora::Json &b) {
    if (!(a == b)) {
        std::cerr << "  " << what << ":\n    CORA.cpp " << a.dump() << "\n    oracle   " << b.dump()
                  << "\n";
    }
    return a == b;
}

/// A dimension or a count, exact.
inline bool agree(const std::string &what, int64_t a, int64_t b) {
    if (a != b) {
        std::cerr << "  " << what << ": " << a << " in CORA.cpp, " << b << " in the oracle\n";
    }
    return a == b;
}

inline bool agree(const std::string &what, bool a, const cora::lean::Certified &b) {
    return agree(what, a, b.value);
}

/// A predicate of one set answers a 0-d mask, which is the oracle's bool.
inline bool agree(const std::string &what, const cora::sets::Mask &a, bool b) {
    return agree(what, static_cast<bool>(a), b);
}

inline bool agree(const std::string &what, const cora::sets::Mask &a,
                  const cora::lean::Certified &b) {
    return agree(what, static_cast<bool>(a), b.value);
}

/// A predicate on points answers a mask (N), a flag per point, which is the oracle's bool for each
/// point asked alone.
inline bool agree(const std::string &what, const cora::sets::Mask &a, const std::vector<bool> &b) {
    const std::vector<double> flags = a.tensor().data();
    bool ok = flags.size() == b.size();
    for (std::size_t k = 0; ok && k < b.size(); ++k) {
        ok = agree(what + " [" + std::to_string(k) + "]", flags[k] != 0.0, static_cast<bool>(b[k]));
    }
    return ok;
}

inline bool agree(const std::string &what, const std::vector<int64_t> &a,
                  const std::vector<int64_t> &b) {
    if (a != b) {
        std::cerr << "  " << what << ": the indices differ\n";
    }
    return a == b;
}

/// A point result against a point interval of the oracle: both of its bounds.
inline bool agree(const std::string &what, const cora::Tensor &a, const cora::lean::Interval &b) {
    const bool inf = agree(what + ".inf", a, b.inf()); // both are reported
    return agree(what + ".sup", a, b.sup()) && inf;
}

/// A 1 x 1 tensor (CORA.cpp's scalar results) against the oracle's number.
inline bool agree(const std::string &what, const cora::Tensor &a, double b) {
    return agree(what, a.data()[0], b);
}

/// The interval hull of CORA.cpp's result against the oracle's, to a relative `rel`, for an
/// operation that sums in another order than CORALean's (a few ulp of the sums, not bits), in
/// every pass: the interval enclosure of CORA.cpp's zonotope and of the oracle's, bound by bound.
inline void check_hull(const cora::sets::Zonotope &mine, const cora::lean::Zonotope &theirs,
                       double rel = 1e-10) {
    const cora::sets::Interval box = mine.interval();
    const auto [inf, sup] = theirs.interval().gather();
    const std::vector<double> a = box.inf().data(), b = inf.data(), c = box.sup().data(),
                              d = sup.data();
    bool ok = a.size() == b.size();
    for (std::size_t i = 0; ok && i < a.size(); ++i) {
        ok = std::abs(a[i] - b[i]) <= rel * (1 + std::abs(b[i])) &&
             std::abs(c[i] - d[i]) <= rel * (1 + std::abs(d[i]));
    }
    test::check(ok, op_name() + ": the interval enclosure of the oracle's result");
}

/// CORA.cpp's interval inside the oracle's, for an op whose oracle answer is a wider enclosure (the
/// tests `*_enclosure` and `*_bound`, which are not bit-exact).
inline void check_inside(const cora::sets::Interval &mine, const cora::lean::Interval &theirs) {
    const std::vector<double> lo = mine.inf().data(), hi = mine.sup().data();
    const std::vector<double> blo = theirs.inf().gather().data(),
                              bhi = theirs.sup().gather().data();
    bool ok = lo.size() == blo.size();
    for (std::size_t i = 0; ok && i < lo.size(); ++i) {
        // another backend may round a bound across the oracle's, within the pass's tolerance
        const auto below = [](double x, double y) {
            return x <= y || (pass() != "lean" && cora::within_tol(x, y, tolerance()));
        };
        ok = below(blo[i], lo[i]) && below(hi[i], bhi[i]);
        if (!ok) {
            std::cerr << "  " << op_name() << " [" << i << "]: [" << detail::bits(lo[i]) << ", "
                      << detail::bits(hi[i]) << "] is not inside [" << detail::bits(blo[i]) << ", "
                      << detail::bits(bhi[i]) << "]\n";
        }
    }
    test::check(ok, op_name() + ": inside the oracle's interval");
}


// The checks a test calls --------------------------------------------------------------------

/// CORA.cpp's result agrees with the oracle's in the running pass, under the name `op`: bit for
/// bit on lean, within the tolerance on another backend.
template <class A, class B>
void check(const std::string &op, const A &cora_result, const B &lean_result) {
    test::check(agree(op, cora_result, lean_result),
                op + (pass() == "lean" ? ": exactly the oracle's result"
                                       : ": the oracle's result within tol on " + pass()));
}

/// The check of the running pass, for the op of `run`.
template <class A, class B>
void check(const A &cora_result, const B &lean_result) {
    check(op_name(), cora_result, lean_result);
}

/// The check of a polynomial zonotope that has new identifiers (the oracle numbers its factors by
/// position): the identifiers agree up to a renaming, everything else as `check` (#436).
inline void check_renamed(const std::string &op, const cora::sets::PolyZonotope &cora_result,
                          const cora::lean::PolyZonotope &lean_result) {
    test::check(agree(op, cora_result, lean_result, true),
                op + (pass() == "lean" ? ": exactly the oracle's result, up to the identifiers"
                                       : ": the oracle's result within tol on " + pass()));
}

/// The same, for the op of `run`.
inline void check_renamed(const cora::sets::PolyZonotope &cora_result,
                          const cora::lean::PolyZonotope &lean_result) {
    check_renamed(op_name(), cora_result, lean_result);
}

/// The doubles as a 1 x n tensor with every -0 read as 0 and every NaN as the positive one: the
/// oracle's values are rationals (no negative zero) and its NaN on the wire has no sign.
inline cora::Tensor without_negative_zero(const std::vector<double> &values) {
    std::vector<double> v = values;
    for (double &x : v) {
        x = std::isnan(x) ? std::numeric_limits<double>::quiet_NaN() : (x == 0.0 ? 0.0 : x);
    }
    return cora::Tensor::from_data(v, {1, static_cast<int64_t>(v.size())});
}

/// The passes to run: $CORACPP_ORACLE_PASS, else lean and the default backend (if not lean).
inline std::vector<std::string> passes() {
    const char *only = std::getenv("CORACPP_ORACLE_PASS");
    if (only && *only) {
        return {only};
    }
    const std::string other = cora::backend().name();
    if (other == "lean") {
        return {"lean"};
    }
    return {"lean", other};
}

/// Calls body(Random&) once per pass with the same seed, the oracle at dtype nearest: on the
/// lean backend, and on each other backend of `passes()` within `tol` of the oracle's answer. An
/// error that leaves the body is a failed check.
template <class F>
void run(const std::string &op, F body, cora::Tol tol = std::nullopt) {
    // a name with a dot is an op of the oracle (`zonotope.enlarge`); one without is a generic test
    if (op.find('.') != std::string::npos && !serves(op)) {
        return;
    }
    op_name() = op;
    tolerance() = tol;
    for (const std::string &name : passes()) {
        pass() = name;
        const cora::BackendScope backend(name);
        const cora::lean::DTypeScope dtype("nearest");
        Random rnd(7);
        run_case(op + " on " + name, [&] { body(rnd); });
    }
    pass() = "lean";
}

/// run with a tolerance of its own for the backend pass; `tol.reason` says why.
template <class F>
void run(const std::string &op, F body, const Tolerance &tol) {
    run(op, body, cora::Tol(tol.tol));
}

} // namespace test::oracle

// ---------------------------------------  END OF CODE  ---------------------------------------- //
