"""Copy the numbers from outputs/ into the Results section of README.md."""
import re

from common import OUTPUT_DIR, ROOT

parts = ["## Results", ""]
for title, name in (("SVM and KNN (DR or no DR)", "classical_results.txt"),
                    ("MobileNetV2 (grade 0-4)", "cnn_results.txt")):
    text = (OUTPUT_DIR / name).read_text().rstrip()
    parts += [f"### {title}", "", "```", text, "```", ""]
parts += ["![Confusion matrix](outputs/confusion_matrix.png)", "",
          "![Training curves](outputs/training_curves.png)", "", ""]

readme = ROOT / "README.md"
new, count = re.subn(r"## Results\n.*?(?=## Limitations)", lambda m: "\n".join(parts),
                     readme.read_text(encoding="utf-8"), flags=re.S)
if not count:
    raise SystemExit("README.md needs '## Results' followed later by '## Limitations'.")
readme.write_text(new, encoding="utf-8")
print("README.md updated with your results.")
