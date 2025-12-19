"""
Simple launcher to run multiple instances of the PCGTSP solver in parallel.
Usage example (from repository root):
    python PCGTSP/run_parallel.py p43.1 p43.2 p43.3 p43.4

This launcher will:
- detect CPU logical cores via os.cpu_count()
- compute threads per process = max(1, floor(cpu_count / num_processes))
- start each solver as a subprocess: `python gurobi_pcgtsp_2.0.py <instance> <threads>`
- wait for all processes to finish and report exit codes

Notes:
- Ensure `gurobi_pcgtsp_2.0.py` can accept instance name and optional thread count (we've modified it accordingly).
- Ensure your Gurobi license allows multiple concurrent solver processes.
"""
import os
import sys
import math
import subprocess
from pathlib import Path

def main(instances):
    if not instances:
        print("Usage: python run_parallel.py <instance1> <instance2> ...")
        sys.exit(1)

    cpu_count = os.cpu_count() or 1
    num_procs = len(instances)
    threads_per_proc = max(1, cpu_count // num_procs)

    print(f"Detected {cpu_count} logical CPUs, launching {num_procs} processes, {threads_per_proc} threads each")

    procs = []
    script = Path(__file__).parent / 'gurobi_pcgtsp_2.0.py'
    python_exe = sys.executable or 'python'

    for inst in instances:
        # Arguments: <instance> <threads>
        args = [python_exe, str(script), inst, str(threads_per_proc)]
        print(f"Starting: {" " .join(args)}")
        p = subprocess.Popen(args)
        procs.append((inst, p))

    # Wait for completion
    exit_codes = {}
    for inst, p in procs:
        ret = p.wait()
        exit_codes[inst] = ret
        print(f"Instance {inst} exited with code {ret}")

    print("All done. Summary:")
    for inst, code in exit_codes.items():
        print(f"  {inst}: exit {code}")

if __name__ == '__main__':
    # Instances can be passed as command-line args
    instances = sys.argv[1:]
    main(instances)
