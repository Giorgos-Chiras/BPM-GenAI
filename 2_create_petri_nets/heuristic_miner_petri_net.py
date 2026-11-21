import pm4py


def discover_heuristics_petri_net(log):
    net, initial_marking, final_marking = pm4py.discover_petri_net_heuristics(log, dependency_threshold=0.5)

    return net, initial_marking, final_marking