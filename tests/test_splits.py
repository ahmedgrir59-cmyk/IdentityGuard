import unittest
import numpy as np
from biometric.trainer import _valid_split, _split_with_fixed_test

class SplitTests(unittest.TestCase):
    def test_two_three_four_people_with_four_sessions(self):
        for people in (2,3,4):
            labels = np.repeat([f'user{i}' for i in range(people)], 4)
            train,val,test = _valid_split(labels)
            self.assertEqual(len(set(train)&set(val)), 0)
            self.assertEqual(len(set(train)&set(test)), 0)
            self.assertEqual(len(set(val)&set(test)), 0)
            for indices in (train,val,test):
                self.assertEqual(len(set(labels[indices])), people)
            self.assertEqual(len(train)+len(val)+len(test),len(labels))

    def test_fixed_prior_holdout_is_excluded_from_new_candidate_splits(self):
        labels = np.repeat(["person_a_01", "person_d_02", "person_e_01"], [6, 10, 6])
        session_ids = [f"session-{i}" for i in range(len(labels))]
        held_out = ["session-0", "session-6", "session-16"]
        train, val, test = _split_with_fixed_test(labels, session_ids, held_out)
        self.assertEqual(set(session_ids[i] for i in test), set(held_out))
        self.assertFalse(set(train) & set(val))
        self.assertFalse(set(train) & set(test))
        self.assertFalse(set(val) & set(test))
        self.assertEqual(set().union(set(train), set(val), set(test)), set(range(22)))

if __name__ == '__main__':
    unittest.main()
