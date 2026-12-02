"""Re-run the CV evaluations (E1, E4, E4b) to record per-fold accuracies.
E3, E5, guard, priority and cost are deterministic and kept from the checkpoint."""
import run_experiments, run_final
if __name__ == "__main__":
    run_experiments.main(); run_final.main()
