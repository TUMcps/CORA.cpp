// test_reach_set_analyzer_soundness - the Kleene signals of random boxes against sampled states

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/reachSetAnalyzer.m:reachSetAnalyzer
// CORA: specification/reachSetAnalyzer.m:analyze
// CORA: specification/reachSetAnalyzer.m:analyzeSingle
// CORA: specification/reachSetAnalyzer.m:analyzeTimeInterval
// CORA: specification/reachSetAnalyzer.m:signals
// PROPERTY: specification/reachSetAnalyzer.m:reachSetAnalyzer
// PROPERTY: specification/reachSetAnalyzer.m:analyze
// PROPERTY: specification/reachSetAnalyzer.m:analyzeSingle
// PROPERTY: specification/reachSetAnalyzer.m:analyzeTimeInterval
// PROPERTY: specification/reachSetAnalyzer.m:signals

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/rng.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/reach_set_analyzer.h"
#include "cora/specification/stl_interval.h"
#include "reach_set_analyzer_testing.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using cora::dynamics::ReachSet;
using cora::sets::Interval;
using cora::sets::Set;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A box [lo, hi] of the plane, by its bounds.
struct Box {
    std::array<double, 2> lo, hi;
};

/// A branch of random boxes, a random walk over steps of random length from t0.
struct Branch {
    std::vector<Box> boxes;
    std::vector<double> times;
};

/// The halfspace a x <= c of a proposition, by its numbers.
struct Half {
    double a1, a2, c;
};

/// A random branch of n boxes from t0, starting near the point (x, y).
Branch random_branch(Rng &rng, int n, double t0, double x, double y) {
    Branch br{{}, {t0}};
    for (int k = 0; k < n; ++k) {
        const std::vector<double> u = rng.uniform(5, 0.0, 1.0);
        x += 2 * u[0] - 1;
        y += 2 * u[1] - 1;
        br.boxes.push_back({{x - u[2], y - u[3]}, {x + u[2], y + u[3]}});
        br.times.push_back(br.times.back() + 0.25 + u[4]);
    }
    return br;
}

/// The reachable set of a branch with the given parent.
ReachSet<Set> to_reach_set(const Branch &br, int64_t parent) {
    ReachSet<Set> R;
    for (std::size_t k = 0; k < br.boxes.size(); ++k) {
        const Box &b = br.boxes[k];
        R.time_interval.emplace_back(
            Interval(test::vec({b.lo[0], b.lo[1]}), test::vec({b.hi[0], b.hi[1]})));
        R.time_interval_times.push_back({br.times[k], br.times[k + 1]});
    }
    R.parent = parent;
    return R;
}

/// Whether the point (x, y) satisfies a x <= c.
bool holds(const Half &h, double x, double y) { return h.a1 * x + h.a2 * y <= h.c; }

/// Whether every corner of a box satisfies the halfspace (then the whole box does), or none.
std::array<bool, 2> corners(const Half &h, const Box &b) {
    bool all = true, none = true;
    for (int i = 0; i < 4; ++i) {
        const bool v = holds(h, i % 2 ? b.hi[0] : b.lo[0], i / 2 ? b.hi[1] : b.lo[1]);
        all = all && v;
        none = none && !v;
    }
    return {all, none};
}

/// Property: at a time inside a step of a path, true means every state of the box satisfies the
/// proposition and false that none does; for a box and a halfspace both are decided exactly, so
/// the value is true, false or unknown as the corners say. A mask changes nothing where it is true.
void soundness(const std::string &b) {
    Rng rng(31);
    int decided = 0;
    bool sound = true, exact = true, masked_ok = true;
    for (int trial = 0; trial < 40; ++trial) {
        // a root branch with two children, starting where the root ends
        const Branch root = random_branch(rng, 4, 0, 0, 0);
        const Box &last = root.boxes.back();
        const double cx = (last.lo[0] + last.hi[0]) / 2, cy = (last.lo[1] + last.hi[1]) / 2;
        const std::array<Branch, 2> kids = {random_branch(rng, 3, root.times.back(), cx, cy),
                                            random_branch(rng, 3, root.times.back(), cx, cy)};
        const double dur = std::min(kids[0].times.back(), kids[1].times.back());
        // two random halfspaces
        std::vector<Half> hs;
        std::map<std::string, AtomicProposition> aps;
        for (int i = 0; i < 2; ++i) {
            const std::vector<double> u = rng.uniform(3, -1.0, 1.0);
            hs.push_back({u[0], u[1], 2 * u[2]});
            aps.emplace("p" + std::to_string(i), rsa_test::halfspace(u[0], u[1], 2 * u[2]));
        }
        // a random mask of p0: true on one window
        const std::vector<double> w = rng.uniform(2, 0.0, dur);
        const StlInterval win(std::min(w[0], w[1]), std::max(w[0], w[1]));
        const FiniteSignal<bool> mask = FiniteSignal<bool>::indicator(dur, win);
        const ReachSetAnalyzer a(aps, dur);
        const ReachSetAnalyzer am(aps, dur, {{"p0", mask}});
        const std::vector<ReachSet<Set>> R = {to_reach_set(root, -1), to_reach_set(kids[0], 0),
                                              to_reach_set(kids[1], 0)};
        const std::vector<KleeneSignals> paths = a.analyze(R);
        const std::vector<KleeneSignals> mpaths = am.analyze(R);
        if (paths.size() != 2 || mpaths.size() != 2) {
            sound = false;
            continue;
        }
        for (int p = 0; p < 2; ++p) {
            // the boxes and times of the path
            std::vector<Box> boxes = root.boxes;
            std::vector<double> times = root.times;
            boxes.insert(boxes.end(), kids[p].boxes.begin(), kids[p].boxes.end());
            times.insert(times.end(), kids[p].times.begin() + 1, kids[p].times.end());
            for (std::size_t k = 0; k < boxes.size(); ++k) {
                if (times[k + 1] > dur) {
                    break;
                }
                const double t = times[k] + rng.uniform(0.05, 0.95) * (times[k + 1] - times[k]);
                for (int i = 0; i < 2; ++i) {
                    const std::string name = "p" + std::to_string(i);
                    const Kleene v = paths[p].at(name).at(t);
                    const std::array<bool, 2> c = corners(hs[i], boxes[k]);
                    const Kleene want = c[0]   ? Kleene::true_
                                        : c[1] ? Kleene::false_
                                               : Kleene::unknown;
                    exact = exact && v == want;
                    decided += v != Kleene::unknown;
                    // sampled states of the box
                    for (int s = 0; s < 6; ++s) {
                        const std::vector<double> u = rng.uniform(2, 0.0, 1.0);
                        const Box &bx = boxes[k];
                        const bool h = holds(hs[i], bx.lo[0] + u[0] * (bx.hi[0] - bx.lo[0]),
                                             bx.lo[1] + u[1] * (bx.hi[1] - bx.lo[1]));
                        sound = sound && (v != Kleene::true_ || h) && (v != Kleene::false_ || !h);
                    }
                    if (i == 1 || mask.at(t)) {
                        masked_ok = masked_ok && mpaths[p].at(name).at(t) == v;
                    }
                }
            }
        }
    }
    check(sound, b + ": true and false hold for the sampled states");
    check(exact, b + ": a box against a halfspace is decided as its corners say");
    check(masked_ok, b + ": a mask changes nothing where it is true");
    check(decided > 50, b + ": many values are decided");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(soundness);
    return test::finish("test_reach_set_analyzer_soundness");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
