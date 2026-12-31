"""Samples GPU power, utilisation, memory and temperature once per second into a CSV."""
import subprocess
import sys
import time

QUERY = "power.draw,utilization.gpu,memory.used,temperature.gpu"


def main() -> None:
    path = sys.argv[1]
    with open(path, "a", encoding="utf-8") as handle:
        if handle.tell() == 0:
            handle.write("epoch_s,power_w,utilization_pct,memory_mib,temperature_c\n")
        while True:
            reading = subprocess.run(
                ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True,
            ).stdout.strip().replace(" ", "")
            handle.write(f"{time.time():.1f},{reading}\n")
            handle.flush()
            time.sleep(1.0)


if __name__ == "__main__":
    main()
