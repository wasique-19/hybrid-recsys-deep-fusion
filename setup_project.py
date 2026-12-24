from pathlib import Path
dirs = ["data/raw","data/processed","notebooks","src/preprocessing",
        "src/baselines","src/evaluation","models",
        "reports/figures","reports/metrics","reports/tables",
        "app/templates","app/static","tests"]
for d in dirs:
    Path(d).mkdir(parents=True, exist_ok=True)
for p in ["src","src/preprocessing","src/baselines","src/evaluation"]:
    (Path(p) / "__init__.py").touch()
print("Project structure ready")