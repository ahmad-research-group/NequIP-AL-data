#!/usr/bin/env python3
"""
ASE + NequIP NEB script:
- Relax endpoints from img1.cif, img2.cif
- Create NEB images
- Run NEB optimization
- Save pathway structures to XYZ
- Save energy trajectory during NEB

Usage:
  python run_neb_nequip.py
"""

import os
import numpy as np

from ase.io import read, write
from ase.optimize import BFGS
from ase.mep import NEB
from ase.optimize import BFGS
from ase.calculators.singlepoint import SinglePointCalculator

# --- NequIP calculator ---
from nequip.integrations.ase import NequIPCalculator


# -------------------------
# User settings
# -------------------------
MODEL_PATH = "compiled_model_ens1_initial_mlip.nequip.pth"
IMG1_CIF   = "img1.xsf"
IMG2_CIF   = "img2.xsf"

DEVICE = "cuda"   # "cpu" if needed
FMAX_ENDPOINT = 0.05   # eV/Å endpoint relax criterion
FMAX_NEB      = 0.05   # eV/Å NEB relax criterion
N_IMAGES_TOTAL = 8     # total images INCLUDING endpoints (>= 2)

SPRING_K = 0.01         # eV/Å^2, typical range 0.05–0.2
CLIMBING = False

# Output files
OUTDIR = "neb_out_initial_mlip"
ENDPOINT1_RELAXED = os.path.join(OUTDIR, "img1_relaxed.cif")
ENDPOINT2_RELAXED = os.path.join(OUTDIR, "img2_relaxed.cif")
PATH_XYZ          = os.path.join(OUTDIR, "neb_path.xyz")
ENERGY_TRAJ_NPY   = os.path.join(OUTDIR, "neb_energy_traj.npy")
ENERGY_TRAJ_TXT   = os.path.join(OUTDIR, "neb_energy_traj.txt")
FINAL_ENERGIES_TXT= os.path.join(OUTDIR, "final_image_energies.txt")


def make_calc():
    """Create a fresh NequIP calculator instance."""
    return NequIPCalculator.from_compiled_model(
        compile_path=MODEL_PATH,
        device=DEVICE,
        chemical_species_to_atom_type_map=True
    )


def relax_endpoint(atoms, fmax, out_cif, label):
    """
    Relax a structure and write relaxed CIF.
    Uses a fresh calculator attached to the atoms.
    """
    atoms = atoms.copy()
    atoms.calc = make_calc()
    atoms.info['total_charge'] = [[0.0]]
    opt = BFGS(atoms, trajectory=os.path.join(OUTDIR, f"{label}_relax.traj"), logfile=os.path.join(OUTDIR, f"{label}_relax.log"))
    opt.run(fmax=fmax)
    write(out_cif, atoms)
    return atoms


class NEBEnergyLogger:
    """
    ASE optimizer callback to log per-image energies at every step.
    Stores:
      energies_steps: list of arrays shape (n_images,)
    """
    def __init__(self, images, out_npy, out_txt):
        self.images = images
        self.out_npy = out_npy
        self.out_txt = out_txt
        self.energies_steps = []

        # write header for txt
        with open(self.out_txt, "w") as f:
            f.write("# step  E_img0  E_img1  ...  E_imgN   (eV)\n")

    def __call__(self):
        # energies for each image
        Es = np.array([img.get_potential_energy() for img in self.images], dtype=float)
        self.energies_steps.append(Es)

        step = len(self.energies_steps) - 1
        with open(self.out_txt, "a") as f:
            f.write(f"{step:6d}  " + "  ".join(f"{e: .8f}" for e in Es) + "\n")

        np.save(self.out_npy, np.array(self.energies_steps, dtype=float))


def main():
    os.makedirs(OUTDIR, exist_ok=True)

    # --- read endpoints ---
    img1 = read(IMG1_CIF)
    img2 = read(IMG2_CIF)

    # --- relax endpoints ---
    img1_rel = relax_endpoint(img1, FMAX_ENDPOINT, ENDPOINT1_RELAXED, "img1")
    img2_rel = relax_endpoint(img2, FMAX_ENDPOINT, ENDPOINT2_RELAXED, "img2")

    # --- build images list ---
    n_inner = N_IMAGES_TOTAL - 2
    if n_inner < 0:
        raise ValueError("N_IMAGES_TOTAL must be >= 2")

    images = [img1_rel]
    for _ in range(n_inner):
        im = img1_rel.copy()
        images.append(im)
    images.append(img2_rel)

    # attach calculators (fresh) to each image
    for i, im in enumerate(images):
        im.calc = make_calc()

    # --- NEB setup ---
    neb = NEB(images, k=SPRING_K, climb=CLIMBING, method="improvedtangent")
    neb.interpolate(method="idpp",mic=True)  # generally better than linear

    # --- optimize NEB ---
    neb_log = os.path.join(OUTDIR, "neb_opt.log")
    neb_traj = os.path.join(OUTDIR, "neb_opt.traj")

    # FIRE often works well for NEB; you can swap to BFGS if preferred
    opt = BFGS(neb, trajectory=neb_traj, logfile=neb_log)

    # energy logger callback
    e_logger = NEBEnergyLogger(images, ENERGY_TRAJ_NPY, ENERGY_TRAJ_TXT)
    opt.attach(e_logger, interval=1)

    opt.run(fmax=FMAX_NEB)

    # --- save final path as xyz ---
    # Write all final images to a single xyz (frames = images)
    write(PATH_XYZ, images)

    # --- save final per-image energies summary ---
    final_E = [im.get_potential_energy() for im in images]
    with open(FINAL_ENERGIES_TXT, "w") as f:
        f.write("# image_index   energy_eV\n")
        for i, e in enumerate(final_E):
            f.write(f"{i:4d}   {e: .10f}\n")

    # Also write a "singlepoint" annotated xyz with energies (optional)
    # This helps if your viewer reads per-frame energy from xyz comments.
    annotated_xyz = os.path.join(OUTDIR, "neb_path_annotated.xyz")
    annotated_images = []
    for im in images:
        im2 = im.copy()
        e = im.get_potential_energy()
        fcs = im.get_forces()
        im2.calc = SinglePointCalculator(im2, energy=e, forces=fcs)
        annotated_images.append(im2)
    write(annotated_xyz, annotated_images)

    print("Done.")
    print(f"Relaxed endpoints: {ENDPOINT1_RELAXED}, {ENDPOINT2_RELAXED}")
    print(f"Final NEB path xyz: {PATH_XYZ}")
    print(f"Annotated path xyz: {annotated_xyz}")
    print(f"Energy trajectory txt: {ENERGY_TRAJ_TXT}")
    print(f"Energy trajectory npy: {ENERGY_TRAJ_NPY}")
    print(f"Final energies: {FINAL_ENERGIES_TXT}")


if __name__ == "__main__":
    main()
