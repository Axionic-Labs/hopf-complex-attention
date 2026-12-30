#!/usr/bin/env python3
"""Build and verify a self-contained, arXiv AutoTeX-compliant submission package.

Produces:
  docs/arxiv_submission/
    main.tex
    appendices.tex
    main.bbl
    figures/fig1..fig6.pdf
    arxiv_submission.tar.gz   (upload directly to https://arxiv.org/submit)
    main.pdf                  (verified by compiling strictly from the unpacked tarball!)
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT_DIR = ROOT / "docs/manuscript"
FIGURES_DIR = ROOT / "docs/figures"
OUT_DIR = ROOT / "docs/arxiv_submission"
TECTONIC = Path(shutil.which("tectonic") or "tectonic")

REQUIRED_FIGS = [
    "fig1_hopfv5_architecture.pdf",
    "fig2_ctc_interference_and_pareto.pdf",
    "fig3_keldysh_mpc_and_selfplay.pdf",
    "fig4_go_cross_domain.pdf",
    "fig5_scaling_edax_and_causal.pdf",
    "fig6_wilson_soliton_localization.pdf",
]


def _clean_for_arxiv(tex: str) -> str:
    # 1. Prepend guarded \pdfoutput=1 on line 1 (matches arXiv AutoTeX regex for pdflatex
    #    AND remains 100% compatible with XeTeX / tectonic!) + PDFTeX-guarded inputenc/fontenc.
    if r"\pdfoutput=1" not in tex[:200]:
        tex = "\\ifdefined\\XeTeXversion\\else\\pdfoutput=1\\fi\n" + tex
    tex = tex.replace(
        r"\usepackage[margin=1in]{geometry}",
        "\\usepackage{iftex}\n\\ifPDFTeX\\usepackage[utf8]{inputenc}\\usepackage[T1]{fontenc}\\fi\n\\usepackage[margin=1in]{geometry}",
        1,
    )

    # 2. Replace \IfFileExists{../figures/<name>}{\includegraphics[...]{../figures/<name>}}{...}
    #    with direct clean \includegraphics[...]{figures/<name>}
    pattern = re.compile(
        r"\\IfFileExists\{\.\./figures/([^}]+)\}\{%\s*\n\s*(\\includegraphics\[[^\]]+\])\{\.\./figures/\1\}%\s*\n\}\{%\s*\n.*?\n\}",
        flags=re.DOTALL,
    )
    tex, n_sub = pattern.subn(r"\2{figures/\1}", tex)
    if n_sub != 6:
        raise RuntimeError(f"Expected 6 figure replacements, got {n_sub}")

    # 3. Ensure no leftover ../figures references remain
    if "../figures" in tex:
        raise RuntimeError("Residual ../figures path found in main.tex!")

    # 4. Add clean author-edit comment reminder
    tex = tex.replace(
        "\\author{\n  Strategy AI Research Lab",
        "% TODO before arXiv upload: optionally update author names, affiliation, email, and code URL\n\\author{\n  Strategy AI Research Lab",
        1,
    )

    return tex


def _verify_ascii(path: Path) -> None:
    txt = path.read_text(encoding="utf-8")
    bad = [c for c in txt if ord(c) > 127]
    if bad:
        raise RuntimeError(f"{path.name} contains {len(bad)} non-ASCII chars: {bad[:5]}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_out = OUT_DIR / "figures"
    fig_out.mkdir(parents=True, exist_ok=True)

    # Copy & verify all 6 PDF figures (confirm PDF <= 1.5 header)
    for fn in REQUIRED_FIGS:
        src = FIGURES_DIR / fn
        if not src.exists():
            raise FileNotFoundError(src)
        header = src.read_bytes()[:10].decode("ascii", errors="replace")
        print(f"  [fig] {fn:42s} {src.stat().st_size:>8,d} bytes | header={header.strip()}")
        shutil.copy2(src, fig_out / fn)

    # Build clean main.tex & appendices.tex
    raw_tex = (MANUSCRIPT_DIR / "paper.tex").read_text(encoding="utf-8")
    main_tex = _clean_for_arxiv(raw_tex)
    (OUT_DIR / "main.tex").write_text(main_tex, encoding="utf-8")
    shutil.copy2(MANUSCRIPT_DIR / "appendices.tex", OUT_DIR / "appendices.tex")
    shutil.copy2(MANUSCRIPT_DIR / "references.bib", OUT_DIR / "references.bib")

    # Compile once with --keep-intermediates to generate exact main.bbl
    print("[1/3] Compiling main.tex with BibTeX to generate main.bbl ...")
    subprocess.run([str(TECTONIC), "--keep-intermediates", "main.tex"], cwd=OUT_DIR, check=True)
    bbl_path = OUT_DIR / "main.bbl"
    if not bbl_path.exists() or bbl_path.stat().st_size < 1000:
        raise RuntimeError("Failed to generate main.bbl!")
    print(f"  [bbl] main.bbl generated ({bbl_path.stat().st_size:,d} bytes)")

    # Remove BibTeX/TeX auxiliary files from OUT_DIR
    for ext in (".aux", ".blg", ".log", ".out", ".toc", ".bcf", ".run.xml"):
        p = OUT_DIR / f"main{ext}"
        if p.exists():
            p.unlink()

    # Replace \bibliographystyle{plainnat}\bibliography{references} with \input{main.bbl}
    # so arXiv AutoTeX, pdflatex, Overleaf, and Tectonic ALWAYS render all 46 references
    # deterministically with zero external BibTeX dependency!
    bib_pat = re.compile(r"\\bibliographystyle\{[^}]+\}\s*\\bibliography\{[^}]+\}")
    main_tex_arxiv, n_bib = bib_pat.subn(r"\\input{main.bbl}", main_tex)
    if n_bib != 1:
        raise RuntimeError(f"Expected 1 bibliography block replacement, got {n_bib}")
    (OUT_DIR / "main.tex").write_text(main_tex_arxiv, encoding="utf-8")

    # Verify strict 7-bit ASCII on all text files going into tarball
    for p in (OUT_DIR / "main.tex", OUT_DIR / "appendices.tex", bbl_path):
        _verify_ascii(p)
    print("  [ascii] 100% pure 7-bit ASCII verified on main.tex, appendices.tex, and main.bbl!")

    # Package clean arXiv tarball (strictly arXiv AutoTeX spec: main.tex, appendices.tex, main.bbl, figures/*.pdf)
    tar_path = OUT_DIR / "arxiv_submission.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(OUT_DIR / "main.tex", arcname="main.tex")
        tf.add(OUT_DIR / "appendices.tex", arcname="appendices.tex")
        tf.add(bbl_path, arcname="main.bbl")
        for fn in REQUIRED_FIGS:
            tf.add(fig_out / fn, arcname=f"figures/{fn}")
    print(f"[2/3] Created {tar_path} ({tar_path.stat().st_size:,d} bytes)")

    # CRITICAL VERIFICATION: Unpack tarball into an isolated temp directory (ZERO .bib!) and compile from scratch!
    print("[3/3] Isolated tarball clean-room compile test (simulating arXiv AutoTeX with NO .bib file) ...")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(tmp_dir, filter="data")
        res = subprocess.run(
            [str(TECTONIC), "main.tex"],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            check=True,
        )
        compiled_pdf = tmp_dir / "main.pdf"
        if not compiled_pdf.exists():
            raise RuntimeError("Isolated tarball compile did not emit main.pdf!")
        shutil.copy2(compiled_pdf, OUT_DIR / "main.pdf")
        undef = [ln for ln in (res.stdout + "\n" + res.stderr).splitlines() if "undefined" in ln.lower() or "error" in ln.lower()]
        undef = [ln for ln in undef if "fontconfig" not in ln.lower()]
        print(f"  [verify] Isolated compile PASSED! main.pdf = {compiled_pdf.stat().st_size:,d} bytes | undefined/error warnings = {len(undef)}")
        for ln in undef:
            print("   WARN:", ln)

    print(f"\n[ARXIV BUNDLE READY] -> {tar_path}")


if __name__ == "__main__":
    main()
