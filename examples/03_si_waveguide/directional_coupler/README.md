# Example 3b. A directional coupler on silicon-on-insulator

**Status on main: pending.** The waveguide scene on main supports the single-strip
tutorial in [Example 3](../README.md). The two-strip geometry and left-arm launch
needed here are pending. The complete command and example output are pending until
the coupler implementation lands on main.

## Geometry and measurement

The coupler consists of two identical parallel silicon strips in silica. The gap is
the clear distance between their inner walls. A pulse launched into the left arm
excites a combination of the even and odd guided supermodes. Their different
propagation constants cause power to transfer between the strips along the
propagation axis.

The planned measurement uses transverse monitors at the design frequency. Each
monitor integrates signed longitudinal power over the left and right half-planes.
The cross fraction is \(P_{\rm right}/(P_{\rm left}+P_{\rm right})\) where the total
power is nonzero. The half-plane integrals include evanescent tails.

## Calculated reference

For equal-power excitation of the even and odd supermodes, the ideal two-mode
transfer curve is \(f_{\rm cross}(z)=\sin^2(\pi z/(2L_c))\), with \(z\) measured
from the source plane and \(L_c=\lambda/(2|n_{\rm even}-n_{\rm odd}|)\). The free-space
wavelength \(\lambda\) and \(L_c\) have the same length units. The ideal curve
reaches an equal split at \(L_c/2\) and full transfer at \(L_c\).

## Feature-branch pilot

The [examples index](../../../docs/examples_index.md) points to PR #137 for the
feature-branch pilot. The pilot tree and run ID, precision, grid and boundary
settings, time-step count, full command, and monitor output are pending. The
supermode indices, coupling lengths, and cross fractions are pending until they can
be tied to that run and its settings.

## Registered acceptance

C1–C4 verdicts and verification details remain pending (TODO(gpu)).
