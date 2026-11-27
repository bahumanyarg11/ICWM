"""KOMODO adapter: documented stub (see docs/decisions.md D-05).

KOMODO (the nodal-diffusion code used in the lab's reactor-control paper,
arXiv:2512.23292) is a Fortran program driven by input decks.  It was not available in
the environment this package was built in, and its input/restart conventions could not
be checked, so no adapter is shipped rather than an untested one.

What an adapter has to provide to plug into every stage of this package:

1. ``reset(rng)``: write an input deck for a randomised initial condition, run the
   steady-state solve, keep the restart file.
2. ``step(action)``: run one control interval from the current restart file with the
   rod-bank / inlet conditions in ``action`` and parse the observation
   (power, axial offset, fuel and moderator temperatures, xenon) from the output.
3. ``get_state`` / ``set_state``: the restart file contents (bytes) *are* the exact state;
   branching is "copy the restart file, change the rod card, run".
4. ``sample_programme``: reuse the generator in :mod:`icwm.sims.reactor`.

With a ~6 s transient per run, one control interval per process launch is the dominant
cost; a persistent KOMODO process (if the code supports stepping) would be preferable.
"""
from __future__ import annotations

from icwm.sims.base import Simulator


class KomodoSim(Simulator):  # pragma: no cover - stub
    name = "komodo"

    def __init__(self, **kwargs):
        raise NotImplementedError(
            "The KOMODO adapter is a documented stub (src/icwm/sims/komodo.py). "
            "Use sim.name: reactor (our point-kinetics model) or sim.name: torax.")
