# Dark Geometry, Book Two: Informational Geometry

This repository holds the third volume of the **Dark Geometry** series by Hugo Hertault: *Informational Geometry. Matter in the Trace*.

The conformal mode of the metric, which the series treats as a dark clock, sees ordinary matter through a single channel: the trace of its stress-energy, $\Theta=\varepsilon-3p$. Radiation has none. In the Standard Model the trace has two sources only, the masses and the trace anomaly that makes nine tenths of the visible mass. The book asks what matter puts in that channel. It applies the information geometry of Fisher, Čencov and Petz to the conformal direction, computes the modular energy of massive fields in large diamonds, and follows the trace ratio of the Hubble diamond, $\mathcal{I}=(1-3w_{\rm tot})/10$, through the thermal history of the universe, an electron mass tied to the total pressure, neutron stars, neutrinos, anomalies and gauge groups. Most of its results are limits and exclusions.

The book rests on one theorem of *Book One*, the trace identity, and on two conjectures that it does not derive: the stationarity principle, which would read the trace ratio as a fraction of entanglement entropy, and the monotonic growth of the trace ratio. It separates what is computed from what is guessed:

* `*` marks a numerical coincidence, kept because it is suggestive, not because it is derived;
* `†` marks a result of this book that was not found in the literature, or a conjecture; the text says which.

The book does not derive the gauge group, the number of generations or the fermion masses, does not solve the strong CP problem, does not determine the cosmological constant, and does not solve the zero-point energy problem of a varying mass. The weight 5/4 of cold matter holds under a hypothesis that is not proved. It says so.

## Contents

| Path | What it is |
|---|---|
| `Dark_Geometry_Book2.pdf` | The compiled book (6 × 9 in, colour, 178 pages) |
| `book/main.tex` | LaTeX master file |
| `book/*.tex` | Front matter, sixteen chapters in four parts, the epilogue, the appendix and the bibliography |
| `book/derivations/` | Python scripts that check the algebra (SymPy) and redo the numbers quoted in the text; the appendix of the book lists them chapter by chapter |
| `book/derivations/lattice_runs/`, `book/derivations/results/` | Stored lattice results and fit summaries read by the scripts |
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

Three scripts can regenerate their inputs from the code of the papers of the series; the usage is at the head of each file:

* `b2_ch3_trace_weight.py` reads the lattice results of the paper *Modular energy of massive scalar fields in large Minkowski and de Sitter diamonds* ([doi:10.5281/zenodo.25008808](https://doi.org/10.5281/zenodo.25008808)), whose code is at [github.com/hugohertault/massive-modular-energy](https://github.com/hugohertault/massive-modular-energy).
* `b2_ch10_numass_fit.py` and `b2_ch10_numass_sat.py` use the likelihood of the paper *Closing the dark clock* ([doi:10.5281/zenodo.24894299](https://doi.org/10.5281/zenodo.24894299)), at [github.com/hugohertault/dark-clock-closure](https://github.com/hugohertault/dark-clock-closure).
* `b2_ch10_numass_class.py` uses the CLASS likelihood of the paper *The dark clock and the cosmological tensions* ([doi:10.5281/zenodo.24956075](https://doi.org/10.5281/zenodo.24956075)), with the Planck `plik-lite` and PR4 lensing data.

The monotonicity tests on posterior chains quoted in Chapter 14 are those of *Book One* (`b1_ch7_iclock.py`).

## Links

* Author: [github.com/hugohertault](https://github.com/hugohertault)
* The Dark Geometry series on Zenodo: [zenodo.org/communities/dark-geometry](https://zenodo.org/communities/dark-geometry)

## Licence

Text, LaTeX sources, cover and scripts: [MIT License](LICENSE).

© Hugo Hertault, 2026.
