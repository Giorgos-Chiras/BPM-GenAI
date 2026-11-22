import pm4py


def discover_inductive_petri_net(log):
    net, initial_marking, final_marking = pm4py.discover_petri_net_inductive(log)

    return net, initial_marking, final_marking