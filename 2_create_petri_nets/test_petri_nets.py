import unittest
from importlib import import_module

q2_full_log = import_module("2_create_petri_nets.q2_full_log")
load_q2_log = q2_full_log.load_q2_log
sort_by_known_timestamps = q2_full_log.sort_by_known_timestamps
to_ordered_event_log = q2_full_log.to_ordered_event_log


# The folder name starts with a number, so the modules are imported by name.
alpha_miner = import_module("2_create_petri_nets.a_miner_petri_net").discover_alpha_petri_net
heuristics_miner = import_module("2_create_petri_nets.heuristic_miner_petri_net").discover_heuristics_petri_net
inductive_miner = import_module("2_create_petri_nets.inductive_miner_petri_net").discover_inductive_petri_net


class PetriNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.log = load_q2_log()
        cls.event_log = to_ordered_event_log(cls.log)

    def check_miner(self, miner):
        net, initial_marking, final_marking = miner(self.event_log)
        self.assertGreater(len(net.places), 0)
        self.assertGreater(len(net.transitions), 0)
        self.assertGreater(len(net.arcs), 0)
        self.assertTrue(initial_marking)
        self.assertTrue(final_marking)

        activities = {transition.label for transition in net.transitions if transition.label is not None}
        self.assertEqual(activities, set(self.log["concept:name"]))

    def test_alpha_miner(self):
        self.check_miner(alpha_miner)

    def test_heuristics_miner(self):
        self.check_miner(heuristics_miner)

    def test_inductive_miner(self):
        self.check_miner(inductive_miner)

    def test_timestamp_order(self):
        sorted_log = sort_by_known_timestamps(self.log)

        self.assertEqual(len(sorted_log), len(self.log))
        self.assertEqual(set(sorted_log["csv_order"]), set(self.log["csv_order"]))

        original_case = self.log[self.log["case:concept:name"] == "Case_5"]["concept:name"].tolist()
        sorted_case = sorted_log[sorted_log["case:concept:name"] == "Case_5"]["concept:name"].tolist()
        self.assertNotEqual(original_case, sorted_case)


if __name__ == "__main__":
    unittest.main()
