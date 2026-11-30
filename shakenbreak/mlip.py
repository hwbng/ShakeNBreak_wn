"""Relax ShakeNBreak distortion folders with ASE calculators (e.g. MLIPs)."""

import os
import warnings
import ase.optimize
from ase.io import read, write

# Per-atom columns written to the output xyz files. Leaves out per-atom energies (and per-atom
# stresses) from the calculator; the total energy and stress are still written in the header.
XYZ_COLUMNS = ["symbols", "positions", "forces"]

def _load_mlip_calculator(mlip: str, model: str, device: str = "cpu",head: str | None = None):
    """Build an ASE calculator for the chosen MLIP."""
    mlip = mlip.lower()

    if mlip == "mace":
        # torch emits FutureWarnings ("torch.jit.script/load is not supported...")
        # when MACE is imported and its model is loaded.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=".*torch.jit.* is not supported in Python 3.14", category=FutureWarning
            )
            try:
                from mace.calculators import MACECalculator, mace_mp
            except ImportError:
                raise ImportError("""MACE is not installed in this environment. Install with
                `pip install shakenbreak[mlips]` or `pip install mace-torch`""")

            # head=None is fine for single-head models; MACE raises for multihead models without a head.
            if os.path.isfile(model):
                calc = MACECalculator(model_paths=model, device=device, default_dtype="float64", head=head)
            else:
                calc = mace_mp(model=model, device=device, default_dtype="float64", head=head)

        if head and head not in calc.available_heads:
            raise ValueError(f"Head '{head}' not in model heads: {calc.available_heads}")
        return calc

    if mlip == "nequip":
        try:
            from nequip.ase import NequIPCalculator
        except ImportError:
            raise ImportError("""NequIP is not installed in this environment. Install with 
            `pip install shakenbreak[mlips]` or `pip install nequip`""")

        return NequIPCalculator.from_compiled_model(model, device=device)

    raise ValueError(f"Unsupported MLIP '{mlip}'. Options: 'mace', 'nequip'.")

def _check_calc_label(atoms, calc_label: str | None, filename: str):
    """
    Raise an error if ``atoms`` (read from ``filename``) was relaxed with a different model
    than ``calc_label``, as energies from different models aren't comparable. Structures
    without a label (e.g. from older runs) can't be checked.
    """
    previous_label = atoms.info.get("calc_label")
    if calc_label and previous_label and previous_label != calc_label:
        raise ValueError(
            f"{filename} was relaxed with '{previous_label}', not '{calc_label}'. Move or delete "
            f"ase_relaxed.xyz and ase_relax_trj.xyz to rerun with the new model, or relax a copy "
            f"of the folders."
        )

def relax_distortion_folder(
    path: str,
    calc,
    optimiser: str = "BFGS",
    fmax: float = 0.05,
    steps: int = 100,
    calc_label: str | None = None,
) -> bool:
    """
    Relax the structure in a single distortion folder with an ASE calculator.

    Relaxes the atomic positions with a fixed cell (as for VASP ``ISIF = 2``), writing a frame
    to ``ase_relax_trj.xyz`` at every step, and the final structure, with energy, forces and
    ``atoms.info["converged"]``, to ``ase_relaxed.xyz`` at the end.

    Folders whose ``ase_relaxed.xyz`` is converged are skipped. Otherwise, if
    ``ase_relax_trj.xyz`` exists (from an unconverged run, or one killed partway through,
    e.g. by the job time limit), the relaxation restarts from its last frame, else from
    ``input_structure.xyz``.

    Args:
        path (:obj:`str`):
            Path to the distortion folder (containing ``input_structure.xyz``).
        calc (:obj:`ase.calculators.calculator.Calculator`):
            ASE calculator to use for the relaxation (e.g. from ``_load_mlip_calculator``).
        optimiser (:obj:`str`):
            Name of an ``ase.optimize`` optimiser (e.g. "BFGS", "LBFGS", "FIRE").
            (Default: "BFGS")
        fmax (:obj:`float`):
            Force convergence criterion, in eV/Å.
            (Default: 0.05)
        steps (:obj:`int`):
            Maximum number of optimiser steps for this run.
            (Default: 100)
        calc_label (:obj:`str`):
            Label identifying the model used (e.g. "mace:mh-0:omat_pbe"), saved as
            ``atoms.info["calc_label"]`` in ``ase_relaxed.xyz`` and every trajectory frame.
            If an existing ``ase_relaxed.xyz`` or trajectory has a different label, an error
            is raised rather than mixing results from different models. If ``None``, no
            check is done.
            (Default: None)

    Returns:
        :obj:`bool`: Whether the relaxation is converged.
    """
    output_file = os.path.join(path, "ase_relaxed.xyz")
    trajectory_file = os.path.join(path, "ase_relax_trj.xyz")

    # Path for printing, relative to where the command was run ("./Unperturbed" -> "Unperturbed").
    # When run within the distortion folder itself, use its name rather than "."
    folder_name = os.path.normpath(path)
    if folder_name == ".":
        folder_name = os.path.basename(os.getcwd())

    # Skip folders that are already converged
    if os.path.isfile(output_file):
        previous = read(output_file)
        _check_calc_label(previous, calc_label, output_file)
        if previous.info.get("converged"):
            print(f"{folder_name} already converged, skipping...")
            return True

    # If no converged structure file exists, restart from last trajectory frame
    restarting = os.path.isfile(trajectory_file)
    if restarting:
        print(f"Relaxing {folder_name} (restarting from last frame of ase_relax_trj.xyz)...")
        atoms = read(trajectory_file, index=-1)
        _check_calc_label(atoms, calc_label, trajectory_file)
    else:
        print(f"Relaxing {folder_name}...")
        atoms = read(os.path.join(path, "input_structure.xyz"))

    atoms.calc = calc

    if calc_label:
        # Record the model in every frame (and the final structure), so restarts can be checked
        atoms.info["calc_label"] = calc_label

    # load optimisation algorithm
    opt_algo = getattr(ase.optimize, optimiser)
    opt = opt_algo(atoms, logfile=os.path.join(path, "ase_relax.log"))

    def write_frame():
        """Append the current structure, energy and forces to the trajectory file."""
        # On restart, step 0 is the final structure of the previous run, which is
        # already the last frame in the file, so don't write it again
        if restarting and opt.nsteps == 0:
            return
        write(trajectory_file, atoms, format="extxyz", append=True, columns=XYZ_COLUMNS)

    # Write a frame at every optimiser step
    opt.attach(write_frame)

    atoms.info["converged"] = bool(opt.run(fmax=fmax, steps=steps))

    write(output_file, atoms, format="extxyz", columns=XYZ_COLUMNS)
    status = f"converged after {opt.nsteps} steps" if atoms.info["converged"] else f"not converged after {steps} steps"
    print(f"{folder_name}: {status}")
    return atoms.info["converged"]