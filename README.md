# 2D Incompressible Navier-Stokes Solver

Projection (Chorin) method on a MAC staggered grid. NumPy / SciPy / Matplotlib.

- Problem 1: Poiseuille flow (periodic in x, no-slip walls). Validated against the discrete exact solution.
- Problem 2: Lid-driven cavity (implemented, NOT yet validated; reference: Ghia et al. 1982).

Run: `conda activate ns_solver`, then `python Solver.py`.
Poiseuille needs T=150 to converge (viscous time ~ h^2/nu); shorter runs report FAILED because the flow is still developing.
Snapshots are cached as .npy named by (G, NU, NX); set LOAD_SNAPSHOTS = False to force a rerun.
