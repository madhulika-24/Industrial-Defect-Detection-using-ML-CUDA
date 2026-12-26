"""Build CPU and (if nvcc exists) CUDA libraries. Run: python cuda/build.py
Windows: use the x64 Native Tools Command Prompt."""
import os, shutil, subprocess
os.chdir(os.path.dirname(os.path.abspath(__file__)))
win = os.name == "nt"; ext = "dll" if win else "so"
def run(c): print(" ".join(c)); subprocess.check_call(c)
if win and shutil.which("cl"):
    run(["cl", "/nologo", "/O2", "/EHsc", "/LD", "cpu.cpp", "/Fe:cpu.dll"])
else:
    run(["g++", "-O2", "-shared", "-fPIC", "cpu.cpp", "-o", "cpu." + ext])
if shutil.which("nvcc"):
    run(["nvcc", "-O2", "-shared", "gpu.cu", "-o", "gpu." + ext] + ([] if win else ["-Xcompiler", "-fPIC"]))
else:
    print("nvcc not found: CPU only")
