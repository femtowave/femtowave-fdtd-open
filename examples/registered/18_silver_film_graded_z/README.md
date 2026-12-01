# Example 18: a 20 nm silver film, with fine cells only where they are needed (graded z)

**Scene:** `pbc`, normal incidence · **Reference:** the exact transfer-matrix (Airy) solution, `tools/tmm.py` ·
**Status:** registration v1, measured (all gates as registered)

## What is simulated

A 20 nm silver film in air, lit at normal incidence, 272.5–999.3 THz (wavelength 300–1100 nm). Silver is the Drude model
of Example 1 case b (ε∞ 9.04603, ωp 1.5779 × 10¹⁶ rad/s, γ 5 × 10¹³ rad/s, time convention e^(−iωt)). According to
the reference (tools/tmm.py), the film is a mirror at 1100 nm (R 0.95, T 0.04), lets about half through at 470 nm,
and is almost transparent at 330 nm (R 0.006, T 0.97), near the plasma edge of this Drude model. A film is laterally uniform, so the periodic scene simulates it with one cylinder much wider than the
cell (`--radius-um 100`, an 8 × 8-cell cell; see Example 2 / `examples/registered/02_thin_film_RTA`).

The film needs small cells across its thickness (2 nm = 10 cells), but the air around it does not. With
`--dz-fine-nm`, the z spacing is 2 nm on the film and coarse elsewhere, joined by geometric ramps (ratio 2^(1/4) ≈
1.19). The physical layout is the same in every run: CPML 0.512 µm, source 32 nm from it, reflection monitor 160 nm
after the source, 320 nm from the monitor to the film.

## Registration v1 (2026-11-21, fixed before any run; band changed to 300–1100 nm by the owner before any run)

| run | z spacing | gate | tolerance |
|---|---|---|---|
| g8 | 8 nm in the air and CPML, 2 nm on the film | F1: max\|R − R_TMM\| and max\|T − T_TMM\| | ≤ 2e-3 |
| uni2 | 2 nm everywhere | F2: the same | ≤ 2e-3 |
| g16 | 16 nm → 2 nm | F3 (reverse test): the same must **exceed** 2e-3 | > 2e-3 |
| uni8 | 8 nm everywhere (the film is 3 cells = 24 nm) | reported only | — |

The tolerance 2e-3 is that of `examples/registered/02_thin_film_RTA` part a. **Why F3 must fail:** a coarse lattice has a
slightly different numerical impedance from a fine one, so each ramp reflects at order (k dz)², and a strongly
reflecting film and the ramp form a weak cavity (docs/limitations.md section 18). The coarser the air cells, the
larger the effect. Expectation from earlier measurements on a similar case (a fitted silver model, 330–1000 THz,
documented there, not this exact setup): about 5e-3 with 16 → 2 nm, about 8e-4 with 4 → 2 nm. If F1 fails, it stays
red. Every run's Nz and loop time are printed and reported.

What this example is and is not: an accuracy test of graded z against an exact solution, with an honest cost line.
For a laterally uniform film the saving is small: the time step is set by the 2 nm cell either way, and the lateral
grid is tiny. Grading saves cells, and therefore time, when the structure has many lateral cells as well, for
example Example 2's cylinders. That is an inference until it is measured.

## Result (RTX 3060, fp32, 2026-11-21, all five runs and the judging together: 14 s)

![20 nm silver film: femtowave on the exact TMM curves, and the error of each grid setting](figures/silver_film.png)

| run | z cells (Nz) | largest \|ΔR\|, \|ΔT\| from TMM | gate |
|---|---|---|---|
| uniform 2 nm (the example) | 1026 | 4.9e-4 | F2 ≤ 2e-3: **pass** |
| graded 8 → 2 nm | 289 | 2.0e-3 (1.984e-3) | F1 ≤ 2e-3: **pass, with no margin** |
| graded 16 → 2 nm | 171 | 4.7e-3 | F3 must exceed 2e-3: **exceeds, as required** |
| uniform 8 nm (film = 3 cells = 24 nm) | — | 9.7e-2 | reported |

The first build of the code took 473 s on that machine; the example itself runs in seconds.

## Quick setting, recommended setting, warnings

* **Quick setting (the example):** uniform 2 nm in z (10 cells across the 20 nm film), CPML 0.512 µm, 40000 steps.
  Error 5e-4 against the exact solution, well inside the 1–3 % expected of an example.
* **Recommended for published numbers:** the same, and check that halving the cell (1 nm) changes R and T by less than
  the accuracy you claim.
* **Warning, film thickness in cells:** the film must be a whole number of cells, and at least about 10. At 8 nm cells
  the film becomes 3 cells = 24 nm instead of 20 nm, and R and T are off by up to 9.7e-2 (about 10 %).
* **Warning, graded z next to a mirror:** grading z saves z cells (289 instead of 1026 here), but each ramp reflects a
  little, and the reflecting film turns that into a small cavity. Coarse cells of 8 nm are at the limit (2.0e-3);
  16 nm doubles the error (4.7e-3). For a film, grading saves little time anyway, because the time step is set by the
  2 nm cells.
* **Warning, absorbing layers:** the CPML here is 0.512 µm, about half the longest wavelength. That a thinner one would
  hurt this film is an inference from the doped-silicon cylinder example, where a 1.92 µm CPML on a 15 µm wavelength
  did not converge (energy plateau 3.4e-4, R/T bias 8.6e-3; PR #120); it has not been measured on this film.
* **Run length:** the example runs a fixed 40000 steps (`--auto-stop-enabled 0`), which is what was measured. With the
  automatic shutoff of PR #122 (`--auto-stop-enabled 1`, default level 1e-6) a film this thin is expected to stop much
  earlier; its stop step, time and the change in R, T are `TODO(gpu)` and will be added when run.

## Verdict

* **Good:** one run, exact reference, 4.9e-4 error, the whole example in seconds after the build; and the reverse test
  (16 → 2 nm) fails as it must, so the gate is known to bite.
* **Bad:** the graded-z result passes F1 with no margin at all (1.984e-3 against 2e-3), and on a laterally uniform film
  grading saves cells but hardly any time, so the feature this example is named after is shown at its least useful.

## Run it

```sh
examples/registered/18_silver_film_graded_z/run.sh            # the example: one run, gate F2, a few seconds after the build
examples/registered/18_silver_film_graded_z/run.sh evidence   # also the three runs behind the warnings (F1, F3, uniform 8 nm)
```

