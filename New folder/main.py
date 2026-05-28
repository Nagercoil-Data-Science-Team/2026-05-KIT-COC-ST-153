import os
import subprocess

def run_step(command, step_name):
    print(f"\n{'='*20}")
    print(f"RUNNING STEP: {step_name}")
    print(f"{'='*20}")
    result = subprocess.run(command, shell=True)
    if result.returncode != 0:
        print(f"ERROR in {step_name}")
        return False
    return True

def main():
    steps = [
        ("python data_loader.py", "Data Loading"),
        ("python preprocessing.py", "Preprocessing"),
        ("python causal_model.py", "Causal Modeling"),
        ("python visualizer.py", "Visualization"),
        ("python robustness.py", "Robustness Checks")
    ]
    
    for cmd, name in steps:
        if not run_step(cmd, name):
            break
            
    print("\nProject execution complete. Results are available in 'results/', 'plots/', and 'data/' directories.")

if __name__ == "__main__":
    main()
