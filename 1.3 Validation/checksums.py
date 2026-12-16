# SHA-256 checksums of every numerical result of the study (observable tables,
# correlation matrices, spectra, validation tables and the generation log).
# Comparing results/results_checksums.tsv between two runs shows whether the
# analysis reproduced exactly.

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PATTERNS = ["1.0 Generating Networks/**/*.csv", "Real World Data */*_ensemble/*.csv",
            "1.3 Validation/results/spectra/*", "1.3 Validation/results/validation/*.csv"]

rows = []
for pattern in PATTERNS:
    for path in sorted(ROOT.glob(pattern)):
        if path.is_file() and path.suffix in (".csv", ".json"):
            rows.append(f"{path.relative_to(ROOT)}\t{hashlib.sha256(path.read_bytes()).hexdigest()}")
out = ROOT / "1.3 Validation" / "results" / "results_checksums.tsv"
out.write_text("file\tsha256\n" + "\n".join(rows) + "\n")
print(f"{len(rows)} files -> {out.relative_to(ROOT)}")
