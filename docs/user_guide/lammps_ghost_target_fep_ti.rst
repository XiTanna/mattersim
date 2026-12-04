Alchemical FEP/TI in LAMMPS with Fine-Tuned MatterSim
=====================================================

This module enables alchemical free-energy perturbation (FEP) and
thermodynamic integration (TI) with MatterSim machine-learning potentials in
LAMMPS. One or more *target* atoms are decoupled from their environment along a
coupling parameter :math:`\lambda \in [0, 1]`:

- :math:`\lambda = 0` (real endpoint): the full system is evaluated with the
  fine-tuned MatterSim model.
- :math:`\lambda = 1` (ghost endpoint): the target atoms are removed from the
  machine-learning graph, and their interaction with the environment is replaced
  by a soft-core Lennard-Jones (LJ) term.

Energies and forces are mixed linearly,

.. math::

   U(\lambda) = (1 - \lambda)\, U_\mathrm{real} + \lambda\, U_\mathrm{ghost},

so that :math:`\partial U / \partial \lambda = U_\mathrm{ghost} - U_\mathrm{real}`.
The energies of both endpoints are written to a CSV log during the simulation
for FEP or TI post-processing.

The model is exposed to LAMMPS through the ML-IAP Python interface
(``pair_style mliap``) by
:class:`mattersim.lammps.ghost_target_mliap_wrapper.GhostTargetMatterSimMLIAP`.
Fine-tuned checkpoints produced with
`MatterTune <https://github.com/Fung-Lab/MatterTune>`_ are loaded directly.

LAMMPS Patch
------------

The ML-IAP Python bridge in LAMMPS does not pass atom types, atom IDs or box
dimensions to Python models. A small patch exposes this runtime metadata:

- ``data.types``: LAMMPS atom type of each local and ghost atom, used to
  identify the target atoms.
- ``data.tags``: LAMMPS atom ID of each atom, used to remove duplicated
  periodic images.
- ``data.box_lengths``: current periodic box lengths, used to cap the LJ
  cutoff at half of the shortest box length.

The patch only extends the bridge and is applied to the official LAMMPS
source. It was generated against the 22 July 2025 stable release and tested on
``stable_22Jul2025_update4``:

.. code-block:: text

   LAMMPS tag:      stable_22Jul2025
   LAMMPS commit:   c7ae612a9497437412cb787b78769570f48653dd
   Tested branch:   stable (stable_22Jul2025_update4)
   Patch file:      patches/lammps/0001-mliap-python-expose-types-tags-box-lengths-stable_22Jul2025.patch

Installation
------------

Create a Python environment:

.. code-block:: bash

   conda create -n mattersim-fep python=3.12 -y
   conda activate mattersim-fep
   export PYTHONNOUSERSITE=1

   conda install -c conda-forge cmake -y
   python -m pip install -U pip setuptools wheel "Cython>=0.29.32"

Install PyTorch for your CUDA version. Install ``torch``, ``torchvision`` and
``torchaudio`` from the same index so that their compiled operators match, for
example for CUDA 12.6:

.. code-block:: bash

   python -m pip install torch torchvision torchaudio \
     --index-url https://download.pytorch.org/whl/cu126

Install MatterSim (this repository) and MatterTune:

.. code-block:: bash

   git clone https://github.com/Fung-Lab/MatterTune.git

   python -m pip install -e /path/to/mattersim
   python -m pip install -e ./MatterTune

Build Patched LAMMPS
--------------------

``scripts/build_lammps_mliap_kokkos.sh`` clones LAMMPS, applies the patch and
builds LAMMPS with the ML-IAP, Python and Kokkos (CUDA) packages:

.. code-block:: bash

   cd /path/to/mattersim

   bash scripts/build_lammps_mliap_kokkos.sh \
     --work-root /path/to/lammps-build \
     --ref stable \
     --kokkos-arch AMPERE86

If ``nvcc`` is not on ``PATH``, specify the CUDA installation with
``--cuda-root /path/to/cuda``. Set ``--kokkos-arch`` to match the GPU:

===========  ============================
Arch         GPUs
===========  ============================
VOLTA70      V100
AMPERE80     A100
AMPERE86     RTX A6000, A5000, A4000
ADA89        RTX 4090, L40, L40S
HOPPER90     H100, H200
===========  ============================

The script performs the following steps:

.. code-block:: bash

   git clone https://github.com/lammps/lammps.git
   git checkout stable
   git apply patches/lammps/0001-mliap-python-expose-types-tags-box-lengths-stable_22Jul2025.patch
   cmake -D PKG_ML-IAP=on -D MLIAP_ENABLE_PYTHON=on -D PKG_KOKKOS=on ...
   cmake --build ...
   cmake --install ...
   cmake --build ... --target install-python

By default, LAMMPS is installed into the active conda environment:

.. code-block:: text

   ${CONDA_PREFIX}/bin/lmp
   ${CONDA_PREFIX}/lib/liblammps.so
   ${CONDA_PREFIX}/lib/python*/site-packages/lammps

To build from an existing LAMMPS checkout instead:

.. code-block:: bash

   bash scripts/build_lammps_mliap_kokkos.sh \
     --source-dir /path/to/lammps \
     --build-dir /path/to/lammps/build-mliap-kokkos \
     --skip-clone \
     --kokkos-arch AMPERE86

The patch can also be applied manually:

.. code-block:: bash

   cd /path/to/lammps
   git checkout stable
   git apply /path/to/mattersim/patches/lammps/0001-mliap-python-expose-types-tags-box-lengths-stable_22Jul2025.patch

Verifying the Installation
--------------------------

.. code-block:: bash

   ${CONDA_PREFIX}/bin/lmp -h | head

   python - <<'PY'
   import lammps
   from mattersim.lammps.ghost_target_mliap_wrapper import GhostTargetMatterSimMLIAP
   print("lammps:", lammps.__file__)
   print("wrapper:", GhostTargetMatterSimMLIAP.__name__)
   PY

Use the full path ``${CONDA_PREFIX}/bin/lmp`` if another ``lmp`` executable
appears earlier on ``PATH``.

Usage
-----

Target atoms are identified by LAMMPS atom type. Assign each target atom its
own atom type in the data file and map it to its chemical element in
``pair_coeff``, so that it is treated as the same element by MatterSim.

Create one wrapper per :math:`\lambda` window from a MatterTune checkpoint and
save it for ``pair_style mliap``:

.. code-block:: python

   from mattersim.lammps.ghost_target_mliap_wrapper import GhostTargetMatterSimMLIAP

   model = GhostTargetMatterSimMLIAP.from_mattertune_checkpoint(
       "/path/to/finetuned.ckpt",
       lambda_value=0.5,        # coupling parameter of this window
       target_types=(8,),       # LAMMPS atom type(s) of the target atom(s)
       epsilon=0.00694,         # LJ well depth (eV)
       sigma=2.337,             # LJ diameter (Angstrom)
       lj_cutoff=10.0,          # LJ cutoff (Angstrom)
       energy_log_path="endpoint_energies.csv",
       energy_log_timestep_fs=1.0,
   )
   model.save("model_lambda0.50.pt")

In LAMMPS, load the saved model with
``pair_style mliap unified model_lambda0.50.pt`` and map every atom type to
its element with ``pair_coeff * * <element list>``.

The CSV log contains, for each evaluation, the mixed energy, the real-endpoint
energy, the ghost-endpoint energy with and without the LJ term, and their
differences from the real endpoint. A separately fine-tuned model may be used
for the ghost endpoint through ``ghost_checkpoint``. The LJ parameters should
be chosen for the target species.

Run LAMMPS on one GPU with Kokkos:

.. code-block:: bash

   ${CONDA_PREFIX}/bin/lmp \
     -k on g 1 -sf kk \
     -pk kokkos newton on neigh half \
     -in in.lammps

``pair_style mliap`` requires ``newton on``; with Kokkos, half neighbor lists
must also be requested (``-pk kokkos newton on neigh half``).

Limitations
-----------

- Validated for a single MPI rank on one Kokkos GPU. Multi-rank, domain-
  decomposed runs have not been validated.
- Orthorhombic periodic cells are assumed.
- The soft-core LJ correction uses the minimum-image interaction for each
  target-environment pair, with an effective cutoff of
  ``min(lj_cutoff, L_min / 2)``, where ``L_min`` is the shortest box length.
