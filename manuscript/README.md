# Manuscript

[Eight-page paper](manuscript.pdf) · [Full 34-page report](main.pdf) · [LaTeX source](main.tex) · [Bibliography](references.bib)

The full report includes the mathematical derivations and experiments across five mobility tasks. The short PDF is the supplied eight-page version. Both PDFs are kept as received.

To build the full report, install a TeX distribution with pdfLaTeX, BibTeX and latexmk. Run `make paper` from the repository root. The output goes to `build/manuscript/main.pdf`, leaving both supplied PDFs in place.

For Overleaf, upload the contents of this directory with `figures/` intact, select `main.tex` as the main document and choose pdfLaTeX. The IEEE class, bibliography style and algorithm packages are included. The original `rubric_guide.tex` is a separate drafting aid.

Run `make results-check` from the repository root to verify the generated table rows. See the [results index](../results/) for the underlying data.
