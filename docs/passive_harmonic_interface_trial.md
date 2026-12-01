# Passive harmonic metal interface trial (opt-in)

This is an opt-in single-pulse, broadband experiment for the built-in 20 nm
Drude sphere. It is **not** the magnitude-weighted D-VP-EP of Fan et al. The
D-VP-EP preprocessing screen in `dvpep_metal_screen.md` failed its fixed
material gate for this 300–900 nm Drude case, so its fitted coefficients are
not used here.

## Material rule and scope

For metal volume fraction `f` in an E-centred cube and the squared projection
`u = n_component^2` of the analytic sphere normal, use

```text
eps_parallel = (1-f) + f*eps_Drude
eps_normal   = 1 / ((1-f) + f/eps_Drude)
eps_component = u*eps_normal + (1-u)*eps_parallel
```

The normal term is the classical harmonic mixture, with an interface
resonance; the tangential term is an arithmetic mixture. For the built-in
Drude model, this scalar component response has an **exact** three-pair CCPR
representation: two real Drude poles and one complex-conjugate normal pair.
No frequency-by-frequency FDTD solves or approximate rational fitting are
needed. The volume fraction is sampled with `8^3` midpoint subcells at each
Yee E location only where a cube intersects the analytic sphere; the normal
is radial. The mode is initially restricted to a uniform-grid, single-GPU
open-space solid Drude sphere with the built-in material. Default runs remain
on the existing staircase path. Shells, material JSON, volume absorption
monitor, graded grids, multi-GPU, and the unfused Drude path are rejected in
this first trial until separately validated. Oblique incidence and snapshot
reruns are also rejected while the sparse interface path is being validated.

This diagonal rule can miss off-diagonal interface coupling. It is a safe
material candidate to measure, not an assertion that the 3D sphere error
will improve. Prior 2D studies in `limitations.md` found that stable diagonal
averaging improved the coarse cylinder but did not solve its refinement
problem. The 3D result remains unknown.

## Gates frozen before any V100 sphere run

1. Host material: the analytic CCPR response versus the direct harmonic/
   arithmetic formula has maximum relative error `<=1e-10` over 250–1100 nm
   for 63 interior fractions and 21 normal projections. Sampled loss is
   `>=-1e-10`, centered-Q denominator is positive, and the maximum modulus
   of the local material and representative 1D Yee+ADE step matrices is
   `<=1+1e-8`, including a near-zero damping check. These checks are
   necessary and do not prove all 3D modes stable.
2. V100 validity: production sm70 build; opt-in off is byte-exact versus the
   archived `main` source for the fixed 1 nm full and symmetry runs; opt-in
   sphere run finishes 220 fs without NaN or growing late-time fields;
   full versus two-plane symmetry agrees within 0.5% of each analytic Mie
   peak in EXT and SCA. Vacuum and dielectric results must remain byte-exact.
3. V100 science: use the U21b 20 nm built-in Drude reference, 501 wavelengths
   300–900 nm, 1 nm grid, 12-cell PML and 220 fs. In the 350–470 nm band,
   require at least 20% lower normalized RMS error than U21b in **both** EXT
   (`0.061760832`, threshold `<=0.0494086656`) and SCA (`0.10485951`,
   threshold `<=0.083887608`). EXT/SCA peak heights and FWHM must each move
   toward the same-material analytic Mie value. The 700–900 nm tail may not
   worsen by more than `0.01` of that Mie peak. All cross-sections and the
   full one-pulse spectrum are retained. Report whole-process wall time
   separately; no speed claim follows from a numeric improvement.

Failure of any gate is a negative result, with the raw output and unchanged
thresholds retained. A pass here is limited to this sphere, grid, V100 and
material; it is not a general stability or accuracy proof.

## V100 result at 1 nm (H23a/H23b/H23c)

On the Yee grid, the sphere's curved surface in the baseline is represented as a staircase. The resulting geometry error is a known limitation of the method.
**Inference** — Staircasing contributes to the baseline discrepancies. The trial measures the effects of changing the interface rule and leaves the origin of the remaining errors unresolved.
Body-fitted finite element and discontinuous Galerkin methods represent the curved surface directly. See [limitations §13](limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).

![V100 staircase and passive-interface spectra against Mie](figures/passive_mie_1nm.png)

The opt-in implementation was archived from commit `5f25fc9` (MD5
`18cd83eea09e975bab7d857f58f17f11`). H23a (Slurm `10311143`) passed
the sm70 production build, 6 host tests and a finite 10 fs, 50-wavelength
smoke run. H23b (Slurm `10311481`) ran all 11 controls and opt-in sphere
cases to completion, but its analysis report is **red**: the NaN/Inf log
scanner erroneously matched the configuration key `eps_inf`. H23c (Slurm
`10311635`) copied the H23b raw files and changed only that scanner's word
boundary to exclude underscores. It passed on the HPC CPU node; the original
H23b red report remains part of the record.

All four candidate-default spectra (sphere full and symmetric at 220 fs,
vacuum and dielectric controls at 20 fs) are byte-exact against `main`
`a0c0b35`. The opt-in full and two-plane-symmetry spectra differ by at most
`1.49e-8` of the Mie EXT peak and `1.13e-8` of the SCA peak. The 440 fs
extension differs from 220 fs by at most `3.79e-4` (EXT) and `6.12e-4`
(SCA) of the analytic peak in the 350–470 nm band. This screens for a late
runaway in the observed spectrum; it does not prove every field is bounded.

| Metric, 350–470 nm | `main` staircase | Opt-in interface | Analytic Mie |
|---|---:|---:|---:|
| EXT normalized RMS | 0.0617608 | 0.0301902 | 0 |
| SCA normalized RMS | 0.104860 | 0.0589900 | 0 |
| EXT peak height | 14.5860 | 18.9849 | 22.3632 |
| SCA peak height | 3.65099 | 5.90277 | 8.23538 |
| EXT FWHM, nm | 11.7806 | 7.64977 | 6.78513 |
| SCA FWHM, nm | 12.5758 | 7.29972 | 6.83732 |

The fixed RMS, peak, width and 700–900 nm tail gates all pass. These are
same-material Mie comparisons for the built-in Drude sphere, not a
reproduction of the Ag/Si core-shell figure in Fan et al. One wall-time
observation was 47.83 s (`main` full) versus 51.27 s (opt-in full), and
21.83 s (`main` symmetric) versus 24.90 s (opt-in symmetric). These are
single runs, so they are reported only as cost context, without a speed
verdict.

## Second-grid check at 0.5 nm (H23d)

H23d (Slurm `10311643`) used the same two source archives, 200 grid cells
per side, 0.5 nm spacing, 24-cell PML, two-plane symmetry, 220 fs and 501
wavelengths. Its separate gate, frozen in the job script before execution,
required at least 10% lower 350–470 nm normalized RMS in both EXT and SCA
against same-grid `main`, both peak height and FWHM closer to Mie, and no
tail worsening beyond 0.01 of the Mie peak. The candidate-default spectrum
was byte-exact against `main`; all three runs exited successfully with
finite complete spectra and no log NaN/Inf tokens.

| Metric, 350–470 nm | `main` staircase | Opt-in interface | Analytic Mie |
|---|---:|---:|---:|
| EXT normalized RMS | 0.0375891 | 0.0175342 | 0 |
| SCA normalized RMS | 0.0712165 | 0.0357027 | 0 |
| EXT peak height | 16.8736 | 20.0837 | 22.3632 |
| SCA peak height | 4.75908 | 6.60731 | 8.23538 |
| EXT FWHM, nm | 9.56648 | 7.46327 | 6.78513 |
| SCA FWHM, nm | 10.2892 | 7.60607 | 6.83732 |

The fixed RMS ratios were 0.4665 (EXT) and 0.5013 (SCA); the peak, width
and 700–900 nm tail gates also passed. The 0.5 nm candidate-default and
opt-in wall observations were 162.73 s and 170.25 s. The added interface
work has a cost in these individual runs; a speed verdict needs repeated,
interleaved timing. This second grid strengthens the sphere result but does
not establish accuracy for other shapes, material parameters, or GPUs.
