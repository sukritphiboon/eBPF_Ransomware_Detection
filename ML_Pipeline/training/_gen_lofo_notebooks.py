"""Generate the 4 LOFO notebook wrappers.

Produces thin-wrapper notebooks that pip install + call the CLI scripts;
all heavy logic lives in lofo_pipeline.py.

Run once:
    python ML_Pipeline/training/_gen_lofo_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def md(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in src.splitlines()],
    }


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.splitlines()],
    }


NOTEBOOK_META = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python"},
}


def dump(cells: list[dict], path: Path) -> None:
    nb = {
        "cells": cells,
        "metadata": NOTEBOOK_META,
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1)
    print(f"  wrote {path}")


COLAB_HEAVY = [
    md(
        "# LOFO v478 — Colab Pro+ (heavy families)\n"
        "\n"
        "Runs: BlackBasta, Akira, IceFire, HelloKitty, Nitrogen\n"
        "\n"
        "Runtime: **L4 or A100**.  Mount Drive with "
        "`dataset_final_for_ai/` at the root.\n"
        "\n"
        "Per-epoch checkpoint survives disconnects; reconnect resumes from "
        "the next family via `--resume`."
    ),
    code(
        "from google.colab import drive\n"
        "drive.mount('/content/drive')\n"
        "\n"
        "import os\n"
        "if not os.path.exists('MyProject'):\n"
        "    !git clone https://github.com/sukritphiboon/MyProject.git\n"
        "%cd MyProject\n"
        "!git pull --ff-only"
    ),
    code(
        "!pip install -q fastparquet psutil tqdm scikit-learn torch"
    ),
    code(
        "DATA = '/content/drive/MyDrive/dataset_final_for_ai'\n"
        "!ln -sfn $DATA dataset_final_for_ai\n"
        "!ls -la dataset_final_for_ai | head"
    ),
    code(
        "FAMILIES = ['BlackBasta', 'Akira', 'IceFire', 'HelloKitty', 'Nitrogen']\n"
        "for fam in FAMILIES:\n"
        "    !python ML_Pipeline/training/lofo_run_family.py \\\n"
        "        --family $fam \\\n"
        "        --data-root dataset_final_for_ai \\\n"
        "        --out ML_Pipeline/logs/lofo_v478 \\\n"
        "        --resume --seed 42"
    ),
    code(
        "!python ML_Pipeline/evaluation/lofo_aggregate.py \\\n"
        "  --in-dir ML_Pipeline/logs/lofo_v478 \\\n"
        "  --out-dir ML_Pipeline/logs/lofo_v478\n"
        "!python ML_Pipeline/evaluation/lofo_plots.py \\\n"
        "  --in-dir ML_Pipeline/logs/lofo_v478 \\\n"
        "  --out-dir ML_Pipeline/logs/lofo_v478"
    ),
]


def kaggle_notebook(title: str, families: list[str], include_final: bool = False):
    cells = [
        md(
            f"# LOFO v478 — Kaggle T4 ({title})\n"
            f"\n"
            f"Families: {', '.join(families)}\n"
            + ("\n\n**Also trains the production model at the end.**"
               if include_final else "")
            + "\n"
            + "\n"
            + "Setup:\n"
            + "1. Accelerator: **GPU T4 x2** (NOT P100 — sm_60 dropped).\n"
            + "2. Add Input Dataset: "
              "`sspp1234/ransomware-ebpf-io-dataset-v478`.\n"
            + "3. Run All.  Checkpoints go to `/kaggle/working/`."
        ),
        code(
            "import os, sys\n"
            "# Clone latest code (dataset is provided as Kaggle Input)\n"
            "if not os.path.exists('MyProject'):\n"
            "    !git clone https://github.com/sukritphiboon/MyProject.git\n"
            "os.chdir('MyProject')\n"
            "!git pull --ff-only"
        ),
        code(
            "!pip install -q fastparquet psutil tqdm"
        ),
        code(
            "KAGGLE_DATA = '/kaggle/input/ransomware-ebpf-io-dataset-v478'\n"
            "if not os.path.exists(KAGGLE_DATA):\n"
            "    import glob\n"
            "    cands = glob.glob('/kaggle/input/**/dataset_final_for_ai', recursive=True)\n"
            "    if cands:\n"
            "        KAGGLE_DATA = cands[0]\n"
            "!ln -sfn $KAGGLE_DATA dataset_final_for_ai\n"
            "!ls dataset_final_for_ai | head"
        ),
        code(
            f"FAMILIES = {families!r}\n"
            "for fam in FAMILIES:\n"
            "    !python ML_Pipeline/training/lofo_run_family.py \\\n"
            "        --family $fam \\\n"
            "        --data-root dataset_final_for_ai \\\n"
            "        --out /kaggle/working/lofo_v478 \\\n"
            "        --resume --seed 42"
        ),
    ]
    if include_final:
        cells.append(code(
            "!python ML_Pipeline/training/lofo_final_model.py \\\n"
            "  --data-root dataset_final_for_ai \\\n"
            "  --out /kaggle/working/models/clear_ulstm_v478_final.pth \\\n"
            "  --seed 42"
        ))
    cells.append(code(
        "!ls -la /kaggle/working/lofo_v478 || true"
    ))
    return cells


def main() -> None:
    out = HERE
    dump(COLAB_HEAVY, out / "LOFO_colab_heavy.ipynb")
    dump(
        kaggle_notebook("sukritphiboon", ["Bert", "Guunra", "Lockbit", "Monti"]),
        out / "LOFO_kaggle_1.ipynb",
    )
    dump(
        kaggle_notebook("sukrite.nut", ["RAWorld", "RansomEXX", "Royal"]),
        out / "LOFO_kaggle_2.ipynb",
    )
    dump(
        kaggle_notebook(
            "sukrit.phi (+ final model)",
            ["Sodinokibi", "SougoLock"],
            include_final=True,
        ),
        out / "LOFO_kaggle_3.ipynb",
    )
    print("[DONE] 4 notebooks generated")


if __name__ == "__main__":
    main()
