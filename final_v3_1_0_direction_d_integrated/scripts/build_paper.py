"""Regenerate composition assets and compile both PDFs with pdfLaTeX and BibTeX."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MAIN = "UARCap_Manuscript_v3.1.0"
SUPPLEMENT = "Supplementary_Materials_v3.1.0"


def compile_pdfs(latex_dir, binary_dir, log_dir):
    pdflatex = str(binary_dir / "pdflatex") if binary_dir else "pdflatex"
    bibtex = str(binary_dir / "bibtex") if binary_dir else "bibtex"
    run_tex = [pdflatex, "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error"]
    with TemporaryDirectory(prefix="uarcap-latex-") as build_path:
        build_dir = Path(build_path)
        for file in latex_dir.iterdir():
            if file.suffix in (".tex", ".bib"):
                shutil.copy2(file, build_dir)
        shutil.copytree(latex_dir / "figures", build_dir / "figures")

        def run(command):
            result = subprocess.run(command, cwd=build_dir, capture_output=True, text=True,
                                    encoding="utf-8", errors="replace")
            if result.returncode:
                raise SystemExit(result.stdout[-6000:] + result.stderr)

        run([*run_tex, MAIN + ".tex"])
        run([bibtex, MAIN])
        for _ in range(2):
            run([*run_tex, MAIN + ".tex"])
            run([*run_tex, SUPPLEMENT + ".tex"])
        for stem, output in ((MAIN, MAIN + "_Publication"), (SUPPLEMENT, SUPPLEMENT)):
            shutil.copy2(build_dir / (stem + ".pdf"), ROOT / (output + ".pdf"))
            if log_dir:
                shutil.copy2(build_dir / (stem + ".log"), log_dir)
                shutil.copy2(build_dir / (stem + ".aux"), log_dir)
        if log_dir:
            shutil.copy2(build_dir / (MAIN + ".blg"), log_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex-bin", type=Path, help="Directory containing pdfLaTeX and BibTeX")
    parser.add_argument("--log-dir", type=Path, help="Save final TeX and bibliography logs")
    parser.add_argument("--skip-figures", action="store_true", help="Reuse the packaged figure PDFs")
    args = parser.parse_args()
    if args.log_dir:
        args.log_dir.mkdir(parents=True, exist_ok=True)
    scripts = ["build_master_verified_data.py", "generate_composition_tables.py"]
    if not args.skip_figures:
        scripts.append("generate_v3_1_figures.py")
    for filename in scripts:
        subprocess.run([sys.executable, str(ROOT / "scripts" / filename)], check=True)
    compile_pdfs(ROOT / "latex", args.tex_bin, args.log_dir)
    print("Compiled", MAIN + "_Publication.pdf", "and", SUPPLEMENT + ".pdf")


if __name__ == "__main__":
    main()
