"""test_signals - the truth values and the logic signals in Python.
"""

# Authors:       Claude Opus 5.5, Claude Sonnet 5.6
# Written:       15-December-2026
# Last update:   01-January-2027
# Reviewed:      ---

# CORA authors: Florian Lercher, Benedikt Seidl
# CORA: specification/kleene.m:and
# CORA: specification/kleene.m:fromBool
# CORA: specification/kleene.m:not
# CORA: specification/kleene.m:or
# CORA: specification/fourValued.m:and
# CORA: specification/fourValued.m:fromBool
# CORA: specification/fourValued.m:fromKleene
# CORA: specification/fourValued.m:not
# CORA: specification/fourValued.m:or
# CORA: specification/signals/@pointSegmentSignal/allTrue.m
# CORA: specification/signals/@pointSegmentSignal/anyTrue.m
# CORA: specification/signals/@pointSegmentSignal/combine.m
# CORA: specification/signals/@pointSegmentSignal/cutAtFirstFallingEdge.m
# CORA: specification/signals/@pointSegmentSignal/findIntervals.m
# CORA: specification/signals/@pointSegmentSignal/findLast.m
# CORA: specification/signals/@pointSegmentSignal/indicator.m
# CORA: specification/signals/@pointSegmentSignal/pointSegmentSignal.m
# CORA: specification/signals/@pointSegmentSignal/set.m
# CORA: specification/signals/@pointSegmentSignal/until.m
# CORA: specification/signals/kleeneSignal.m:and_
# CORA: specification/signals/kleeneSignal.m:at
# CORA: specification/signals/@pointSegmentSignal/private/priv_atIdx.m
# CORA: specification/signals/@pointSegmentSignal/private/priv_relevantValueIdx.m
# CORA: specification/signals/kleeneSignal.m:combine
# CORA: specification/signals/kleeneSignal.m:eq
# CORA: specification/signals/kleeneSignal.m:findIntervals
# CORA: specification/signals/kleeneSignal.m:fromBoolSignal
# CORA: specification/signals/kleeneSignal.m:indicator
# CORA: specification/signals/kleeneSignal.m:kleeneSignal
# CORA: specification/signals/kleeneSignal.m:not
# CORA: specification/signals/kleeneSignal.m:or_
# CORA: specification/signals/kleeneSignal.m:set
# CORA: specification/signals/kleeneSignal.m:toBoolSignal
# CORA: specification/signals/kleeneSignal.m:until
# CORA: specification/signals/fourValuedSignal.m:and_
# CORA: specification/signals/fourValuedSignal.m:at
# CORA: specification/signals/fourValuedSignal.m:combine
# CORA: specification/signals/fourValuedSignal.m:conclusiveInterval
# CORA: specification/signals/fourValuedSignal.m:eq
# CORA: specification/signals/fourValuedSignal.m:findIntervals
# CORA: specification/signals/fourValuedSignal.m:fourValuedSignal
# CORA: specification/signals/fourValuedSignal.m:fromKleeneSignal
# CORA: specification/signals/fourValuedSignal.m:indicator
# CORA: specification/signals/fourValuedSignal.m:merge
# CORA: specification/signals/fourValuedSignal.m:not
# CORA: specification/signals/fourValuedSignal.m:or_
# CORA: specification/signals/fourValuedSignal.m:set
# CORA: specification/signals/fourValuedSignal.m:toKleeneSignal
# CORA: specification/signals/fourValuedSignal.m:uniformSignal
# CORA: specification/signals/fourValuedSignal.m:until
# CORA: specification/signals/logicSignal.m:and
# CORA: specification/signals/logicSignal.m:or
# CORA: specification/signals/@finiteSignal/at.m
# CORA: specification/signals/@finiteSignal/combine.m
# CORA: specification/signals/@finiteSignal/cutoff.m
# CORA: specification/signals/@finiteSignal/findIntervals.m
# CORA: specification/signals/@finiteSignal/finiteSignal.m
# CORA: specification/signals/@finiteSignal/indicator.m
# CORA: specification/signals/@finiteSignal/max.m
# CORA: specification/signals/@finiteSignal/set.m
# CORA: specification/signals/@finiteSignal/until.m
# CORA: specification/signals/tentativeKleeneSignal.m:emptySignal
# CORA: specification/signals/tentativeKleeneSignal.m:getInterval
# CORA: specification/signals/tentativeKleeneSignal.m:observe
# CORA: specification/signals/tentativeKleeneSignal.m:setInvalid
# CORA: specification/signals/tentativeKleeneSignal.m:tentativeKleeneSignal
# CORA: specification/finiteKleeneSignalBuilder.m:finiteKleeneSignalBuilder
# CORA: specification/finiteKleeneSignalBuilder.m:kleeneSignal
# CORA: specification/finiteKleeneSignalBuilder.m:setPossiblyFalse
# CORA: specification/finiteKleeneSignalBuilder.m:setPossiblyTrue

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora


sp = cora.specification
K, F = sp.Kleene, sp.FourValued
B = sp.PointSegmentSignal
I = sp.StlInterval


class TruthValues(unittest.TestCase):
    def test_kleene(self):
        # the tables of CORA's test: and, or, not, fromBool
        self.assertEqual(K.true_ & K.unknown, K.unknown)
        self.assertEqual(K.false_.and_(K.unknown), K.false_)
        self.assertEqual(K.unknown | K.true_, K.true_)
        self.assertEqual(K.unknown.or_(K.false_), K.unknown)
        self.assertEqual(~K.true_, K.false_)
        self.assertEqual(K.unknown.not_(), K.unknown)
        self.assertEqual(K.from_bool(True), K.true_)

    def test_four_valued(self):
        # inconclusive is absorbed by false in a conjunction and by true in a disjunction
        self.assertEqual(F.inconclusive & F.false_, F.false_)
        self.assertEqual(F.inconclusive & F.unknown, F.inconclusive)
        self.assertEqual(F.inconclusive | F.true_, F.true_)
        self.assertEqual(F.unknown.or_(F.inconclusive), F.inconclusive)
        self.assertEqual(~F.inconclusive, F.inconclusive)
        self.assertEqual(F.from_bool(False), F.false_)
        self.assertEqual(F.from_kleene(K.unknown), F.unknown)


class PointSegmentSignals(unittest.TestCase):
    def test_construction_and_values(self):
        # a signal of points and segments, and a malformed one
        s = B([0, 1, 3], [True, True, False, False, True, True])
        self.assertEqual((s.at(0.5), s.at(1), s.at(4)), (True, False, True))
        self.assertEqual(s.time_points, [0, 1, 3])
        with self.assertRaises(cora.errors.WrongInputInConstructor):
            B([0, 1], [True, False, False, False])

    def test_logic_and_until(self):
        # CORA's first until case, and the operators
        l1 = B([0, 1, 3], [True, True, False, False, True, True])
        r1 = B([0, 4, 6], [True, True, False, False, True, True])
        self.assertEqual(l1.until(I(0, 1, True), r1), B([0, 4, 5], [True, True, False, False, True, True]))
        self.assertEqual(~(l1 & r1), (~l1) | (~r1))
        self.assertEqual(B.and_([l1, r1]), l1 & r1)
        self.assertEqual(B.or_([l1, r1]), l1 | r1)
        self.assertEqual(l1.not_(), ~l1)
        self.assertEqual(B.combine(lambda v: v[0] != v[1], [l1, r1]), (l1 & ~r1) | (~l1 & r1))
        # the shifts are exact: the until ends at 1.25 - 2^-60, so it is false at 1.25
        near = B.uniform_signal(True).until(I(2.0 ** -60, 0.25), B.indicator(I(1, 1.25), True, False))
        self.assertEqual((near.at(0.75), near.at(1.25 - 2.0 ** -52), near.at(1.25)), (True, True, False))

    def test_queries(self):
        # CORA's queries on a signal with a false segment
        s = B([0, 1, 3], [True, True, False, False, True, True])
        self.assertTrue(s.any_true(I(0, 1)))
        self.assertFalse(s.all_true(I(0, 1)))
        self.assertTrue(s.all_true(I(3, 10)))
        self.assertFalse(s.all_true())
        self.assertFalse(s.any_true(I(1, 3, True, False)))
        self.assertEqual(s.find_intervals(False), [I(1, 3, True, False)])
        self.assertEqual(s.find_last(False), (3, False))
        self.assertEqual(s.set(I(1, 3), True), B.uniform_signal(True))
        expected = B([0, 3, 4], [False, False, True, True, True, False])
        self.assertEqual(B.indicator(I(3, 4), True, False), expected)
        self.assertEqual(B([0, 1, 2], [False, True, True, False, True, True]).cut_at_first_falling_edge(),
                         B([0, 1], [False, True, True, False]))
        # equality up to a tolerance, and the set and indicator
        self.assertTrue(s.isequal(B([0, 1.25, 3], [True, True, False, False, True, True]), 0.5))
        self.assertNotEqual(s, ~s)

    def test_kleene_signal(self):
        k = sp.KleeneSignal([0, 1], [K.true_, K.unknown, K.false_, K.false_])
        self.assertEqual(k.to_bool_signal(True), B([0, 1], [True, True, False, False]))
        with self.assertRaises(cora.errors.NotDefined):
            k.to_bool_signal()
        self.assertEqual(sp.KleeneSignal.from_bool_signal(B.uniform_signal(True)).at(2), K.true_)
        u = sp.KleeneSignal.indicator(I(0, 5, True, False), K.true_, K.false_).until(I(0, 1), k)
        self.assertEqual(u.at(0), K.true_)

    def test_four_valued_signal(self):
        f = sp.FourValuedSignal.indicator(I(0, 1), F.true_, F.inconclusive)
        self.assertEqual(f.conclusive_interval(I()), I(0, 1))
        g = sp.FourValuedSignal.uniform_signal(F.false_)
        self.assertEqual(f.merge(g), g)
        # the conversions and the until
        self.assertEqual(f.to_kleene_signal(K.false_).at(2), K.false_)
        u = sp.KleeneSignal.uniform_signal(K.unknown)
        self.assertEqual(sp.FourValuedSignal.from_kleene_signal(u).at(0), F.unknown)
        self.assertEqual(f.until(I(0, 1), f).at(0), F.true_)
        with self.assertRaises(cora.errors.NotDefined):
            f.to_kleene_signal()


class FiniteSignals(unittest.TestCase):
    def test_boolean(self):
        # CORA's at, cutoff, set and until cases
        s = sp.FiniteSignal([1.2, 2.3, 3.0], [True, False, True])
        self.assertEqual((s.at(1.2), s.at(2.3), s.duration), (False, True, 3.0))
        self.assertEqual(s.cutoff(2.0).time, [1.2, 2.0])
        self.assertEqual(s.set(I(1, 2), True).time, [2.0, 2.3, 3.0])
        # CORA's first until
        p = sp.FiniteSignal([1, 3, 4, 14, 16], [False, True, False, True, False])
        q = sp.FiniteSignal([4, 6, 12, 16], [False, True, False, True])
        u = p.until(I(2, 4), q)
        self.assertEqual((u.time, u.value), ([8, 12, 16], [False, True, False]))
        self.assertEqual(sp.FiniteSignal.indicator(3.0, I(2.3, 2.7)).value, [False, True, False])
        with self.assertRaises(cora.errors.WrongValue):
            s.at(4)

    def test_kleene(self):
        s1 = sp.FiniteKleeneSignal([1.2, 2.4, 2.7, 3.9, 4.0, 4.5, 6.7],
                                   [K.true_, K.unknown, K.false_, K.unknown, K.false_, K.true_, K.unknown])
        s2 = sp.FiniteKleeneSignal([0.9, 1.3, 3.0, 3.9, 4.2, 6.3],
                                   [K.unknown, K.false_, K.true_, K.unknown, K.true_, K.unknown])
        # CORA's conjunction and disjunction
        self.assertEqual((s1 & s2).time, [0.9, 1.3, 2.4, 2.7, 3.9, 4.0, 4.2, 6.3])
        self.assertEqual((s1 | s2).value, [K.true_, K.unknown, K.true_, K.unknown, K.true_, K.unknown])
        self.assertEqual((~s1).value, s1.not_().value)
        self.assertEqual(s1.and_(s2).time, (s1 & s2).time)
        self.assertEqual(s1.or_(s2).value, (s1 | s2).value)
        self.assertEqual(sp.FiniteKleeneSignal.combine(lambda a, b: a & b, s1, s2).value, (s1 & s2).value)
        # the queries
        self.assertEqual(s1.max(I(2.5, 2.6)), K.false_)
        self.assertEqual(s1.find_intervals(lambda v: v == K.true_), [I(0, 1.2), I(4.0, 4.5)])


class Observations(unittest.TestCase):
    def test_tentative_kleene_signal(self):
        # CORA's getInterval and setInvalid cases
        s = sp.TentativeKleeneSignal(B.indicator(I(1, 3, True, False), True, False),
                                     B.indicator(I(2, 4, False, True), True, False))
        g = s.get_interval(I(1, 2))
        self.assertEqual(g, sp.FourValuedSignal.indicator(I(1, 2), F.true_, F.inconclusive))
        r = s.set_invalid(I(2, 3, False))
        self.assertEqual(r.can_be_true, B.indicator(I(1, 2), True, False))
        self.assertEqual(r.can_be_false, B.indicator(I(3, 4), True, False))
        e = sp.TentativeKleeneSignal.empty_signal().observe(I(0, 1), K.unknown)
        self.assertEqual(e.to_four_valued().at(0.5), F.unknown)

    def test_builder(self):
        # CORA's first builder
        b = sp.FiniteKleeneSignalBuilder(10)
        b.set_possibly_true(I(0, 5))
        b.set_possibly_false(I(3, 7))
        b.set_possibly_true(I(7, 9))
        b.set_possibly_true(I(8, 10))
        b.set_possibly_false(I(9, 10))
        s = b.kleene_signal()
        self.assertEqual(s.time, [3, 5, 7, 9, 10])
        self.assertEqual(s.value, [K.true_, K.unknown, K.false_, K.true_, K.unknown])
        self.assertTrue(b.possibly_true_signal.at(0))
        self.assertFalse(b.possibly_false_signal.at(0))
        with self.assertRaises(cora.errors.WrongValue):
            b.set_possibly_true(I(1))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
