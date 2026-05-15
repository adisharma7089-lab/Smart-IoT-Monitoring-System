#!/usr/bin/env python3
"""
QUICK_START.py
Run this first to verify your setup and run a fast demo of all 10 modules.
"""

import subprocess
import sys
import os

def check_python():
    version = sys.version_info
    assert version.major == 3 and version.minor >= 8, "Python 3.8+ required"
    print(f"✓ Python {version.major}.{version.minor}.{version.micro}")

def check_packages():
    required = ["torch", "sklearn", "numpy", "pandas", "matplotlib", "optuna", "filterpy", "yaml"]
    missing = []
    for pkg in required:
        try:
            __import__(pkg if pkg != "sklearn" else "sklearn")
            print(f"  ✓ {pkg}")
        except ImportError:
            print(f"  ✗ {pkg} — MISSING")
            missing.append(pkg)
    return missing

def run_demo():
    print("\nRunning demo pipeline (reduced epochs for speed)...")
    result = subprocess.run([sys.executable, "main.py", "--demo"], capture_output=False)
    return result.returncode == 0

if __name__ == "__main__":
    print("=" * 50)
    print("Smart IoT Platform — Quick Start Check")
    print("=" * 50)

    check_python()
    print("\nChecking packages:")
    missing = check_packages()

    if missing:
        print(f"\n⚠ Missing packages. Install with:")
        print(f"  pip install -r requirements.txt")
        sys.exit(1)
    else:
        print("\n✓ All core packages found.")
        print("\nStarting demo run...")
        success = run_demo()
        if success:
            print("\n✓ Demo completed. Check outputs/ for results.")
        else:
            print("\n✗ Demo failed. Check logs at outputs/pipeline.log")
