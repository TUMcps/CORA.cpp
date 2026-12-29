// test_specification_rows_property - propositions and formulas of temporal logic on random data
//
// A proposition holds at x exactly if its location is one of its own and x[dims] lies in its set, a
// list of specifications is empty exactly without one, the text of a random formula has the
// operators and brackets of its tree, and the times of a chain of operators are the sums of its
// windows.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl, Mark Wetzlinger, Florian Lercher
// CORA: specification/atomicProposition.m:atomicProposition
// CORA: specification/@specification/isempty.m
// CORA: specification/@stl/disp.m
// CORA: specification/@stl/getTimes.m
// PROPERTY: specification/atomicProposition.m:atomicProposition
// PROPERTY: specification/@specification/isempty.m
// PROPERTY: specification/@stl/disp.m
// PROPERTY: specification/@stl/getTimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// An integer in 0..n-1.
int64_t below(Rng &rng, int64_t n) { return int64_t(rng.uniform(0.0, double(n))) % n; }

/// ap(x, loc) = loc in locs and x[dims] in the box.
void propositions_hold_where_the_set_does() {
    Rng rng(121);
    for (int t = 0; t < 12; ++t) {
        const int64_t n = 2 + t % 3, k = 1 + t % 2;
        const std::vector<double> lo = rng.uniform(std::size_t(k), -1, 0),
                                  hi = rng.uniform(std::size_t(k), 0.2, 1);
        std::vector<int64_t> dims;
        dims.reserve(std::size_t(k));
        for (int64_t i = 0; i < k; ++i) {
            dims.push_back((t + i) % n);
        }
        const std::vector<int64_t> locs =
            t % 3 == 0 ? std::vector<int64_t>{} : std::vector<int64_t>{1, 1 + t % 4};
        const AtomicProposition ap(Set(Interval(vec(lo), vec(hi))), dims, locs);
        check(ap.dims() == dims && ap.locs() == locs, "atomicProposition: its dims and locations");
        // random states and locations
        for (int s = 0; s < 8; ++s) {
            const std::vector<double> x = rng.uniform(std::size_t(n), -1.2, 1.2);
            const int64_t loc = below(rng, 6);
            bool holds = locs.empty() || std::find(locs.begin(), locs.end(), loc) != locs.end();
            for (std::size_t i = 0; i < dims.size(); ++i) {
                const double v = x[std::size_t(dims[i])];
                holds = holds && v >= lo[i] && v <= hi[i];
            }
            check(ap.evaluate_point(vec(x), loc) == holds, "atomicProposition: where it holds");
        }
    }
}

/// A list is empty exactly without a specification.
void lists_are_empty_without_specifications() {
    for (int k = 0; k < 6; ++k) {
        std::vector<Specification> specs;
        specs.reserve(std::size_t(k));
        for (int i = 0; i < k; ++i) {
            specs.push_back(
                Specification::safe_set(Interval(vec({double(-i - 1)}), vec({double(i + 1)}))));
        }
        check(is_empty(specs) == (k == 0), "isempty: a list of " + std::to_string(k));
    }
}

/// A random formula and the number of its operators of each kind.
struct Built {
    Stl f;
    int ands = 0, ors = 0, nots = 0, untils = 0, finals = 0, globals = 0, nexts = 0, atoms = 1;
};

Built random_formula(Rng &rng, int depth) {
    const auto x = StlExpr::variables("x", 3);
    if (depth == 0) {
        return {x[std::size_t(below(rng, 3))] < double(below(rng, 9))};
    }
    // one operator on random formulas, counted by its kind
    Built a = random_formula(rng, depth - 1);
    const int64_t op = below(rng, 7);
    if (op == 0 || op == 1 || op == 3) {
        const Built b = random_formula(rng, depth - 1);
        // the counts of both operands
        a.ands += b.ands, a.ors += b.ors, a.nots += b.nots, a.untils += b.untils;
        a.finals += b.finals, a.globals += b.globals, a.nexts += b.nexts, a.atoms += b.atoms;
        if (op == 0) {
            a.f = a.f & b.f, ++a.ands;
        } else if (op == 1) {
            a.f = a.f | b.f, ++a.ors;
        } else {
            a.f = a.f.until(b.f, StlInterval(1, 3)), ++a.untils;
        }
    } else if (op == 2) {
        a.f = ~a.f, ++a.nots;
    } else if (op == 4) {
        // the temporal operators of one formula
        a.f = a.f.finally(StlInterval(0, 2)), ++a.finals;
    } else if (op == 5) {
        a.f = a.f.globally(StlInterval(1, 4)), ++a.globals;
    } else {
        a.f = a.f.next(2), ++a.nexts;
    }
    return a;
}

int count(const std::string &text, const std::string &part) {
    int n = 0;
    for (std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1)) {
        ++n;
    }
    return n;
}

/// The text has the operators, the predicates and matching brackets of the tree.
void texts_have_the_operators_of_the_tree() {
    Rng rng(122);
    for (int t = 0; t < 30; ++t) {
        const Built b = random_formula(rng, 1 + t % 3);
        const std::string s = b.f.to_string();
        check(count(s, " & ") == b.ands && count(s, " | ") == b.ors && count(s, "~") == b.nots,
              "disp: the Boolean operators of " + s);
        check(count(s, " U[1, 3] ") == b.untils && count(s, "F[0, 2](") == b.finals &&
                  count(s, "G[1, 4](") == b.globals && count(s, "X[2, 2](") == b.nexts,
              "disp: the temporal operators of " + s);
        check(count(s, " < ") == b.atoms, "disp: the predicates of " + s);
        int open = 0;
        bool nested = true;
        for (const char c : s) {
            open += c == '(' ? 1 : c == ')' ? -1 : 0;
            nested = nested && open >= 0;
        }
        check(nested && open == 0, "disp: the brackets of " + s);
    }
}

/// The window of finally and globally around next is the sum of the windows.
void times_add_up() {
    Rng rng(123);
    const auto x = StlExpr::variables("x", 1);
    for (int t = 0; t < 20; ++t) {
        const double k = double(below(rng, 4));
        Stl f = x[0] < 1.0;
        double lo = k, hi = k;
        if (k > 0) {
            f = f.next(k);
        }
        const int windows = t % 3;
        for (int w = 0; w < windows; ++w) {
            const double a = double(below(rng, 3)), b = a + 1 + double(below(rng, 3));
            f = w % 2 == 0 ? f.finally(StlInterval(a, b)) : f.globally(StlInterval(a, b));
            lo += a;
            hi += b;
        }
        // the times of the one predicate
        const StlTimes times = f.assign_identifiers().first.get_times();
        check(times.time_int.size() == 1 && times.time_point.size() == 1, "getTimes: one part");
        if (windows > 0) {
            check(times.time_int[0].size() == 1 && times.time_int[0][0] == StlInterval(lo, hi) &&
                      times.time_point[0].empty(),
                  "getTimes: the sum of the windows");
        } else {
            check(times.time_point[0] == std::vector<double>({k}) && times.time_int[0].empty(),
                  "getTimes: the time of a next");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    propositions_hold_where_the_set_does();
    lists_are_empty_without_specifications();
    texts_have_the_operators_of_the_tree();
    times_add_up();
    return test::finish("specification rows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
