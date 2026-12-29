# Prints the library versions of a Kaggle notebook environment WITHOUT installing anything.
# Run it in the notebook whose saved version produced the results, with "Pin to original environment" selected,
# and paste the output into ENVIRONMENT.md. Packages that the original notebook installed with pip at run time
# (chronos-forecasting, optuna, cma, hijridate) cannot be recovered this way: installing them now would give today's
# versions, so this script only reports whether they are already present in the image.
import os, sys, platform, datetime
from importlib import metadata

lines = [f"run at (UTC): {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M}",
         f"Kaggle image build date: {os.environ.get('BUILD_DATE', 'not available')}",
         f"Kaggle image git commit: {os.environ.get('GIT_COMMIT', 'not available')}",
         f"Python: {sys.version.split()[0]} ({platform.platform()})"]
try:
    import torch
    lines += [f"torch: {torch.__version__}", f"torch CUDA build: {torch.version.cuda}",
              f"cuDNN: {torch.backends.cudnn.version()}", f"GPU visible now: {torch.cuda.is_available()}"]
except Exception as e:
    lines.append(f"torch: not importable ({e})")
for dist in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "xgboost", "transformers", "accelerate",
             "huggingface-hub", "chronos-forecasting", "optuna", "cma", "hijridate"]:
    try:
        lines.append(f"{dist}: {metadata.version(dist)}")
    except metadata.PackageNotFoundError:
        lines.append(f"{dist}: not present in this environment")
text = "\n".join(lines)
print(text)
out = "/kaggle/working/versions_kaggle.txt" if os.path.isdir("/kaggle/working") else "versions_kaggle.txt"
open(out, "w").write(text + "\n")
print(f"\nsaved to {out}")
