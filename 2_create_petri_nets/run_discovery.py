
from pathlib import Path

import pandas as pd
import pm4py
from pm4py.algo.analysis.woflan import algorithm as woflan

from .q2_full_log import load_q2_log, sort_by_known_timestamps, to_ordered_event_log
from .a_miner_petri_net import discover_alpha_petri_net
from .heuristic_miner_petri_net import discover_heuristics_petri_net
from .inductive_miner_petri_net import discover_inductive_petri_net


def main():
    log = load_q2_log()

    # Compare the original event order with the timestamp order
    logs = {
        "original": log,
        "timestamp_order": sort_by_known_timestamps(log)
    }

    miners = {
        "Alpha": discover_alpha_petri_net,
        "Heuristics": discover_heuristics_petri_net,
        "Inductive": discover_inductive_petri_net
    }

    output_dir = Path("results/petri_nets")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for log_name, current_df in logs.items():
        current_log = to_ordered_event_log(current_df)
        print("\nDataset:", log_name)
        print("Cases:", len(current_log), "Events:", sum(len(trace) for trace in current_log))

        for name, miner in miners.items():
            net, initial_marking, final_marking = miner(current_log)

            # Evaluate the discovered Petri Net
            soundness = woflan.apply(net, initial_marking, final_marking, parameters={woflan.Parameters.PRINT_DIAGNOSTICS: False})
            fitness_result = pm4py.fitness_token_based_replay(current_log, net, initial_marking, final_marking)
            precision_result = pm4py.precision_token_based_replay(current_log, net, initial_marking, final_marking)

            fitness = round(fitness_result["average_trace_fitness"], 3)
            precision = round(precision_result, 3)

            print("\n", name, "Miner")
            print("Places:", len(net.places))
            print("Transitions:", len(net.transitions))
            print("Arcs:", len(net.arcs))
            print("Sound:", soundness)
            print("Fitness:", fitness)
            print("Precision:", precision)

            # Save the Petri Net diagram
            file_path = output_dir / f"{log_name}_{name.lower()}_petri_net.png"
            pm4py.save_vis_petri_net(net, initial_marking, final_marking, str(file_path))
            print("Saved:", file_path)

            # Store the results for the comparison table
            results.append({
                "Dataset": log_name,
                "Algorithm": name,
                "Places": len(net.places),
                "Transitions": len(net.transitions),
                "Arcs": len(net.arcs),
                "Sound": soundness,
                "Fitness": fitness,
                "Precision": precision
            })

    # Export the comparison table
    comparison = pd.DataFrame(results)
    comparison_path = output_dir / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    print("\nModel Comparison:")
    print(comparison.to_string(index=False))
    print("\nSaved:", comparison_path)


if __name__ == "__main__":
    main()
