# Step 4 registration (before the run)

Continue the immutable Step 3 gates on the chosen spacer 10 nm, radius
60 nm, height 40 nm, period 300 nm design. Run 1.25 nm uniform cells on
RTX 3060 using the verified fp32 production binary. The HPC bridge is
unavailable; X5C3125 has no numerical result. Replacement job: X5C4125.
No wall-clock timeout inside the job or point runner. The registered
100000-step cap, field shutoff and all physical clearances remain fixed.
Check GPU occupancy and hold `/tmp/femtowave_gpu.lock` for the whole run.

CV_cons: max|1-R-T-A| <= 0.001. CV_shutoff: successful exit and explicit
field shutoff. CV_resonance: strongest sampled interior peak, as Step 3.
CV_mesh: all 10/5/2.5/1.25 nm cases required; 2.5 to 1.25 nm shift <=5 nm
and absolute peak-A change <=0.02. Red stays red; missing data are VOID.
The original SW_selection VOID and baseline diagnostic FAIL remain.

The uniform layout formula in src/scene_pbc.cu includes CPML, both monitor
clearances and the object region. At 1.25 nm: Nx=Ny=240, Nz=1144,
65,894,400 cells (excluding allocation halos), rather than the task's
approximate 23 million. Attempt the requested run without shrinking the
registered domain. A memory failure is infrastructure VOID, not CV_mesh FAIL.

If the measured finest pair fails, first assess 0.625 nm memory. Its grid
is 480 x 480 x 2280 = 525,312,000 cells, excluding halos. Six fp32 field
arrays alone require 12,607,488,000 bytes (11.742 GiB); coefficients,
four-pole ADE histories, CPML, monitor buffers and halos are additional.
Do not submit when it does not fit available memory. Record the measured
shift sequence and the limitation: thin-gap resonance converges only with
the graded z axis, issue #244. That phrase is a task-directed limitation;
this uniform-grid study does not itself verify graded-axis convergence.
