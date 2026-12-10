# Dark Geometry, Book Two: Informational Geometry

This repository holds the third volume of the **Dark Geometry** series by Hugo Hertault: *Informational Geometry. Matter in the Trace*.

The conformal mode of the metric sees matter only through the trace of its stress tensor, Θ = ε − 3p. Radiation has none. In the Standard Model the trace has two sources: the masses, set by the mass parameter of the Higgs, and the trace anomaly, which gives QCD nine tenths of the visible mass. Book Zero made the conformal mode into a dark clock; Book One proposed a trace law for it on the entanglement of causal diamonds. This book asks what ordinary matter puts in the trace, and what the geometry of information (Fisher, Čencov, Petz, relative entropy) says about it. It separates what is computed from what is guessed:

* `†` marks a new result of this book or a conjecture (the text says which);
* `*` marks a numerical coincidence, kept because it is suggestive, not because it is derived.

The results are mostly limits: the saturation of the horizon stays below three per cent in the early universe, the total second law fails there, no static star hosts an equilibrium diamond, the clock cannot couple to the QCD anomaly, and if the restricted second law holds the clock's potential cannot oscillate. The book does not derive the gauge group, the generations or the fermion masses, and says so.

## Contents

| Path | What it is |
|---|---|
| `Dark_Geometry_Book2.pdf` | The compiled book (6 × 9 in, colour, 170 pages) |
| `book/main.tex` | LaTeX master file |
| `book/*.tex` | Front matter, sixteen chapters in four parts, the epilogue, one appendix and the bibliography |
| `book/derivations/` | Python scripts that check the algebra (SymPy) and redo the numbers quoted in the text; the appendix of the book lists them chapter by chapter |
| `book/derivations/lattice_runs/` | Lattice results for the modular Hamiltonian of a ball (free massive scalar, 40 sites), read by the script of Chapter 3 |
| `cover/` | KDP paperback full cover (LaTeX and PDF), Kindle front cover (JPEG), back-cover text and Zenodo description |

## Building the book

```sh
cd book
pdflatex main && pdflatex main && pdflatex main
```

The bibliography is written by hand (`thebibliography`), so no BibTeX run is needed. A standard TeX Live installation is enough.

## Running the checks

```sh
pip install numpy scipy sympy
cd book/derivations
for f in b2_ch*.py; do python3 "$f"; done
```

Each script prints the quantities quoted in its chapter and marks each check `PASS` or `FAIL`; all pass. The runs in `lattice_runs/` were produced with the lattice code of Book One (`b1_ch6_modular_ball.py` in [dark-geometry-book1](https://github.com/hugohertault/dark-geometry-book1)) at 260 digits of precision.

## Links

* Author: [github.com/hugohertault](https://github.com/hugohertault)
* The Dark Geometry series on Zenodo: [zenodo.org/communities/dark-geometry](https://zenodo.org/communities/dark-geometry)

## Licence

Text, figures, LaTeX sources and scripts: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). See `LICENSE`.

© Hugo Hertault, 2026.
