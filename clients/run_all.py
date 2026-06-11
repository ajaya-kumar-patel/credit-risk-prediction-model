import subprocess

modules = [
    "bank_a.train",
    "bank_b.train",
    "bank_c.train",
    "bank_d.train",
    "bank_e.train"
]

for module in modules:
    print(f"Running {module}...")
    subprocess.run(
        ["python", "-m", module],
        check=True
    )

print("All scripts completed.")