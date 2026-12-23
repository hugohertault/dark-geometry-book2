# Dark Geometry, Book Two: Informational Geometry

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25547332.svg)](https://doi.org/10.5281/zenodo.25547332)

This repository holds the third volume of the **Dark Geometry** series by Hugo Hertault: *Informational Geometry. Matter in the Trace*.

What does a change of scale reveal about matter? The conformal variation of the metric probes the trace of the stress-energy, $\Theta=\rho-3p$, which vanishes for ideal radiation and is set by masses and by the trace anomaly otherwise. This volume relates the geometry of quantum states to that trace. It follows massive fields inside a ball, the hot plasma of the early universe, dense stars and the dark clock of the series, through the trace ratio of the Hubble diamond, $\mathcal{I}=(1-3w_{\rm tot})/10$.

The trace identity of *Book One*, the proposed entropy interpretation (the stationarity principle) and the monotonicity conjecture have different logical status, and the book keeps them apart:

* `*` marks a numerical coincidence, which carries no evidential weight;
* `†` marks a calculation, proposal or conjecture discussed in this book; the text gives its status.

## Reading the results

The angular comparison of Chapter 3 uses matched probes, and its agreement is numerical. The weight 5/4 of cold matter is conditional on additivity and saturation. The area term of the Fisher information in a ball is a finite-lattice estimate. The thermal history contains decreases in the total trace ratio. The stellar bound requires stated symmetry, pressure and density assumptions. The electron mass of Chapter 8 is a phenomenological ansatz whose fit reduces the Hubble tension without removing it. Chapter 10 compares CPL with and without the clock restriction, which reach the same minimum. The book does not derive the gauge group, the generations or the fermion masses, and does not determine the cosmological constant.

## Contents

| Path | What it is |
|---|---|
| `Dark_Geometry_Book2.pdf` | The compiled book (6 × 9 in, colour, 158 pages) |
| `book/main.tex` | LaTeX master file |
| `book/*.tex` | Front matter, sixteen chapters in four parts, the epilogue, the appendix and the bibliography |
| `book/derivations/` | Python scripts that check the algebra (SymPy) and redo the numbers quoted in the text; the appendix of the book lists them chapter by chapter |
| `book/derivations/lattice_runs/`, `book/derivations/results/` | Stored lattice results, radial profiles and fit summaries read by the scripts |
| `cover/` | KDP paperback full cover (LaTeX and PDF), Kindle front cover (JPEG), back-cover text and Zenodo description |

## Building the book

```sh
cd book
pdflatex main && pdflatex main && pdflatex main
```

The bibliography is written by hand (`thebibliography`), so no BibTeX run is needed. A standard TeX Live installation is enough.

## Running the checks

```sh
pip install numpy scipy sympy mpmath
cd book/derivations
python3 b2_ch1_fisher.py      # and the other b2_*.py scripts
```

Each script prints the quantities quoted in its chapter and marks each check `PASS` or `FAIL`. Without arguments, every script runs on the stored results and passes.

Some scripts can regenerate their inputs, alone or with the code of the papers of the series; the usage is at the head of each file:

* `b2_ch3_trace_weight.py` reads the radial profiles in `lattice_runs/radial/`, which `b2_ch3_radial.py` regenerates at 270 digits (several minutes each). The lattice is that of the paper *Modular energy of massive scalar fields in large Minkowski and de Sitter diamonds* ([doi:10.5281/zenodo.25008808](https://doi.org/10.5281/zenodo.25008808)), whose code is at [github.com/hugohertault/massive-modular-energy](https://github.com/hugohertault/massive-modular-energy).
* `b2_ch10_numass_fit.py` and `b2_ch10_numass_sat.py` use the likelihood of the paper *Closing the dark clock* ([doi:10.5281/zenodo.24894299](https://doi.org/10.5281/zenodo.24894299)), at [github.com/hugohertault/dark-clock-closure](https://github.com/hugohertault/dark-clock-closure).
* `b2_ch10_numass_class.py` uses the CLASS likelihood of the paper *The dark clock and the cosmological tensions* ([doi:10.5281/zenodo.24956075](https://doi.org/10.5281/zenodo.24956075)), with the Planck `plik-lite` and PR4 lensing data.

The monotonicity tests on posterior chains quoted in Chapter 14 are those of *Book One* (`b1_ch7_iclock.py`).

## Links

* Author: [github.com/hugohertault](https://github.com/hugohertault)
* This book on Zenodo: [doi:10.5281/zenodo.25547332](https://doi.org/10.5281/zenodo.25547332) (DOI of all versions)
* The Dark Geometry series on Zenodo: [zenodo.org/communities/dark_geometry](https://zenodo.org/communities/dark_geometry)

## Licence

Text, LaTeX sources, cover and scripts: [MIT License](LICENSE).

© Hugo Hertault, 2026.
