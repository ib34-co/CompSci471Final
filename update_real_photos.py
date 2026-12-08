"""
update_real_photos.py
---------------------
One-click refresh of the real-photo results (handy for the Run button in VS Code):
  1. downloads any missing photos from manifest.csv (skips ones already present)
  2. re-runs make_report_figures.py so report_figures/results.json and the charts
     include every downloaded photo

Output is shown in the terminal and also saved to update_log.txt.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "update_log.txt"


def run(script, log):
    print(f"\n===== python {script} =====", flush=True)
    log.write(f"\n===== python {script} =====\n")
    proc = subprocess.Popen([sys.executable, "-u", script], cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout:
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
    proc.wait()
    log.write(f"[exit code {proc.returncode}]\n")
    return proc.returncode


def main():
    with LOG.open("w", encoding="utf-8") as log:
        log.write(f"python: {sys.executable}\n")
        run("download_images.py", log)          # failures are OK; we use what we have
        code = run("make_report_figures.py", log)
        log.write("\nDONE\n" if code == 0 else "\nFAILED\n")
    print(f"\nFinished. Log saved to {LOG.name}")


if __name__ == "__main__":
    main()
