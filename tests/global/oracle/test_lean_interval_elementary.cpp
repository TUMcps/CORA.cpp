// test_lean_interval_elementary - the elementary functions of Interval against the CORALean oracle
//
// exp, log, tan, atan, sinh, cosh, tanh, asin, acos, asinh, acosh and atanh of an interval, atan2
// of two, and the ellipsoid around one. At dtype nearest the oracle takes the platform's function
// at the end points (its ElemOverride), where CORA.cpp on the lean backend does: the bounds agree
// bit for bit. The intervals are drawn from the domain of each function. Where the box of atan2
// meets the branch cut CORA.cpp's pi is a few ulp above the oracle's. sin, cos and sqrt stay out:
// CORALean bounds sin and cos by a Lipschitz form where CORA takes the exact case analysis, and
// sqrt keeps the bracket of the unchecked roundings that the neural-network relaxations of CORA
// copy.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6
// Written:       21-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// ORACLE: contSet/@interval/exp.m
// ORACLE: contSet/@interval/log.m
// ORACLE: contSet/@interval/tan.m
// ORACLE: contSet/@interval/atan.m
// ORACLE: contSet/@interval/sinh.m
// ORACLE: contSet/@interval/cosh.m
// ORACLE: contSet/@interval/tanh.m
// ORACLE: contSet/@interval/asin.m
// ORACLE: contSet/@interval/acos.m
// ORACLE: contSet/@interval/asinh.m
// ORACLE: contSet/@interval/acosh.m
// ORACLE: contSet/@interval/atanh.m
// ORACLE: contSet/@interval/atan2.m
// ORACLE: contSet/@interval/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/ellipsoid.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kTerms = 20;

/// An interval of n dimensions with bounds drawn from [low, high].
Interval aux_box(test::oracle::Random &rnd, int n, double low, double high) {
    std::vector<double> a(n), b(n);
    for (int i = 0; i < n; ++i) {
        a[i] = rnd.uniform(low, high);
        b[i] = rnd.uniform(low, high);
        if (a[i] > b[i]) {
            std::swap(a[i], b[i]);
        }
    }
    return {test::vec(a), test::vec(b)};
}

/// One function on intervals of the domain [low, high]: the same bounds as the oracle's.
template <class F, class G>
void aux_function(const std::string &name, double low, double high, F mine, G theirs) {
    test::oracle::run("interval." + name, [&](test::oracle::Random &rnd) {
        for (const int n : {1, 4, 6}) {
            const Interval I = aux_box(rnd, n, low, high);
            test::oracle::check(mine(I), theirs(lean::Interval(I)));
        }
    });
}

/// atan2 off the branch cut, in each half-plane and across the axes, and on it.
void aux_atan2(test::oracle::Random &rnd) {
    const auto agree = [](const Interval &y, const Interval &x) {
        test::oracle::check(y.atan2(x), lean::Interval(y).atan2(lean::Interval(x), kTerms, kTerms));
    };
    for (const int n : {1, 4, 6}) {
        const Interval any = aux_box(rnd, n, -3, 3), positive = aux_box(rnd, n, 0.1, 3);
        agree(any, positive);
        agree(positive, any);
        agree(-positive, any);
    }
    // on the cut both are [-pi, pi], CORA.cpp's rounded up
    const Interval on = Interval(test::vec({-1.0, 0.0}), test::vec({1.0, 0.0}));
    const Interval left = Interval(test::vec({-2.0, -1.0}), test::vec({1.0, 0.0}));
    const Interval mine = on.atan2(left),
                   theirs =
                       lean::Interval(on).atan2(lean::Interval(left), kTerms, kTerms).gather_box();
    for (std::size_t i = 0; i < 2; ++i) {
        test::check(mine.inf().data()[i] <= theirs.inf().data()[i] &&
                        mine.sup().data()[i] >= theirs.sup().data()[i] &&
                        mine.sup().data()[i] < 3.15,
                    "atan2: the oracle's [-pi, pi] on the cut");
    }
}

/// The ellipsoid of the scaling s, the square root of n rounded up, of boxes no edge of which is
/// widened, and of a point.
void aux_ellipsoid(test::oracle::Random &rnd) {
    for (int n = 1; n <= 7; ++n) {
        double s = std::sqrt(double(n));
        s = s * s < n ? std::nextafter(s, 2 * s) : s;
        const Interval I = rnd.box(n), point(I.inf(), I.inf());
        for (const Interval &B : {I, point}) {
            const lean::Reply r =
                lean::ask("interval.ellipsoid", {{"I", lean::Interval(B)}, {"sigma", s}});
            // nominal() has the doubles of the reply, so both sides are compared as they are
            const Ellipsoid mine = B.ellipsoid(), theirs = r.get<lean::Ellipsoid>("E").nominal();
            test::oracle::check("center", mine.q(), theirs.q());
            test::oracle::check("shape", mine.Q(), theirs.Q());
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    using L = const lean::Interval &;
    using M = const Interval &;
    aux_function("exp", -5, 5, [](M I) { return I.exp(); }, [](L I) { return I.exp(kTerms); });
    aux_function(
        "log", 0.01, 50, [](M I) { return I.log(); }, [](L I) { return I.log(kTerms, kTerms); });
    // the functions of a bounded domain next
    aux_function("tan", -1.5, 1.5, [](M I) { return I.tan(); }, [](L I) { return I.tan(kTerms); });
    aux_function(
        "atan", -10, 10, [](M I) { return I.atan(); }, [](L I) { return I.atan(kTerms, kTerms); });
    aux_function("sinh", -5, 5, [](M I) { return I.sinh(); }, [](L I) { return I.sinh(kTerms); });
    aux_function("cosh", -5, 5, [](M I) { return I.cosh(); }, [](L I) { return I.cosh(kTerms); });
    aux_function("tanh", -5, 5, [](M I) { return I.tanh(); }, [](L I) { return I.tanh(kTerms); });
    // the inverse functions
    aux_function(
        "asin", -1, 1, [](M I) { return I.asin(); }, [](L I) { return I.asin(kTerms, kTerms); });
    aux_function(
        "acos", -1, 1, [](M I) { return I.acos(); }, [](L I) { return I.acos(kTerms, kTerms); });
    aux_function(
        "asinh", -10, 10, [](M I) { return I.asinh(); },
        [](L I) { return I.asinh(kTerms, kTerms); });
    aux_function(
        "acosh", 1, 30, [](M I) { return I.acosh(); }, [](L I) { return I.acosh(kTerms, kTerms); });
    aux_function(
        "atanh", -1, 1, [](M I) { return I.atanh(); }, [](L I) { return I.atanh(kTerms, kTerms); });
    // two intervals, and another class
    test::oracle::run("interval.atan2", aux_atan2);
    test::oracle::run("interval.ellipsoid", aux_ellipsoid);
    return test::finish("lean interval elementary");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
