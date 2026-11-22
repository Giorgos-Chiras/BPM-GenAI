import pm4py


def discover_alpha_petri_net(log):
    net, initial_marking, final_marking = pm4py.discover_petri_net_alpha(log)

    return net, initial_marking, final_marking