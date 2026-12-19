# spectroscopy/interfaces/elk_interface.py

""" Routines for interfacing with the ELK LAPW code. """

import math
import re
import numpy as np
from spectroscopy.constants import ZERO_TOLERANCE
from spectroscopy import utilities
import os

_ELK_DEFAULT_SYSTEM_NAME = "Unknown Structure"

# --------------------
# ELK Input File IO
# --------------------

def read_elk_in(file_path):
    """
    Read a crystal structure from an ELK input file (elk.in).

    Parameters:
        file_path (str): Path to the elk.in file.

    Returns:
        tuple: (system_name, lattice_vectors, atomic_symbols, atom_positions_frac)
            - system_name (str): System title/name.
            - lattice_vectors (list of np.ndarray): 3x3 array/list of scaled lattice vectors (in Bohr or calculated unit).
            - atomic_symbols (list of str): List of atomic species labels for each atom.
            - atom_positions_frac (list of np.ndarray): Fractional positions of all atoms in the cell.
    """
    system_name = _ELK_DEFAULT_SYSTEM_NAME
    scale = 1.0
    scale1 = 1.0
    scale2 = 1.0
    scale3 = 1.0
    lattice_raw = None
    species_blocks = []

    with open(file_path, 'r') as f:
        lines = f.readlines()

    # Pre-process lines: remove comments starting with ! or # and strip whitespace
    cleaned_lines = []
    for line in lines:
        cleaned = line.split('!')[0].split('#')[0].strip()
        if cleaned:
            cleaned_lines.append(cleaned)

    i = 0
    n_lines = len(cleaned_lines)

    while i < n_lines:
        line = cleaned_lines[i]
        token = line.lower()

        # Parse system name / title
        if token == 'tasks':
            i += 2  # Skip tasks keyword and its value
            continue
        elif token == 'title':
            i += 1
            if i < n_lines:
                system_name = cleaned_lines[i].strip("'\"")
        
        # Parse scale factors
        elif token == 'scale':
            i += 1
            if i < n_lines:
                scale = float(cleaned_lines[i])
        elif token == 'scale1':
            i += 1
            if i < n_lines:
                scale1 = float(cleaned_lines[i])
        elif token == 'scale2':
            i += 1
            if i < n_lines:
                scale2 = float(cleaned_lines[i])
        elif token == 'scale3':
            i += 1
            if i < n_lines:
                scale3 = float(cleaned_lines[i])

        # Parse lattice vectors (avect)
        elif token == 'avect':
            lattice_raw = []
            for _ in range(3):
                i += 1
                vec = [float(x) for x in cleaned_lines[i].split()[:3]]
                lattice_raw.append(vec)

        # Parse atomic species and positions
        elif token == 'atoms':
            i += 1
            nspecies = int(cleaned_lines[i].split()[0])
            for _ in range(nspecies):
                i += 1
                sp_name = cleaned_lines[i].strip("'\"")
                # Remove quotes or paths if species is specified as 'Species/Eq.in'
                sp_symbol = sp_name.split('/')[-1].replace('.in', '').strip()

                i += 1
                natoms = int(cleaned_lines[i].split()[0])

                positions = []
                for _ in range(natoms):
                    i += 1
                    pos = [float(x) for x in cleaned_lines[i].split()[:3]]
                    positions.append(pos)
                
                species_blocks.append((sp_symbol, positions))
        
        i += 1

    if lattice_raw is None:
        raise Exception(f"Error: No lattice vectors ('avect') found in ELK file '{file_path}'.")

    # Apply scaling to lattice vectors
    scale_vec = np.array([scale1, scale2, scale3], dtype=np.float64) * scale
    lattice_vectors = [
        np.array(vec, dtype=np.float64) * scale_vec[idx] 
        for idx, vec in enumerate(lattice_raw)
    ]

    atomic_symbols = []
    atom_positions = []

    for sp_symbol, pos_list in species_blocks:
        for pos in pos_list:
            atomic_symbols.append(sp_symbol)
            atom_positions.append(np.array(pos, dtype=np.float64))

    return system_name, lattice_vectors, atomic_symbols, atom_positions


def write_elk_in(structure, file_path, system_name=_ELK_DEFAULT_SYSTEM_NAME):
    """
    Write a structure to an ELK input file (elk.in format).

    Parameters:
        structure (tuple): (lattice_vectors, atomic_symbols, atom_positions_frac)
        file_path (str): File path to save the ELK input file to.
        system_name (str): System title/name for the ELK block.
    """
    lattice_vectors, atomic_symbols, atom_positions = structure

    # Group atoms by species while maintaining original order of encounter
    atom_groups_symbols = []
    atom_groups = {}

    for symbol, position in zip(atomic_symbols, atom_positions):
        if symbol not in atom_groups_symbols:
            atom_groups_symbols.append(symbol)
            atom_groups[symbol] = []
        atom_groups[symbol].append(position)

    with open(file_path, 'w') as out:
        # Title block
        # Real space lattice vectors block (in atomic units / Bohr by convention in ELK)
        out.write("avec\n")
        for vec in lattice_vectors:
            out.write(f"  {vec[0]: >21.16f}  {vec[1]: >21.16f}  {vec[2]: >21.16f}\n")

        # Atomic species and positions block
        out.write("atoms\n")
        out.write(f"  {len(atom_groups_symbols)}\n")

        for symbol in atom_groups_symbols:
            coords = atom_groups[symbol]
            out.write(f"  '{symbol}.in'\n")
            out.write(f"  {len(coords)}\n")
            for pos in coords:
                out.write(f"    {pos[0]: >19.16f} {pos[1]: >19.16f} {pos[2]: >19.16f}\n")
        out.write("\n")


# --------------------
# ELK Output File IO
# --------------------

_ELK_INTEGER_REGEX = re.compile(r"(?P<value>\d+)")

def parse_elk_out(file_path, extract_list):
    """
    Parse ELK output files (such as INFO.OUT, DYNMAT.OUT, EPSILON_11.OUT, etc.)
    and extract requested spectroscopic/structural parameters.

    Parameters:
        file_path (str): Path to main ELK output file (INFO.OUT).
        extract_list (list of str): List of property tags to extract:
            - 'atomic_masses'
            - 'born_charges'
            - 'epsilon_static'
            - 'phonon_modes'

    Returns:
        dict: Parsed data indexed by requested tags.
    """
    extract_list = [tag.lower() for tag in extract_list]

    for tag in extract_list:
        if tag not in ['atomic_masses', 'born_charges', 'epsilon_static', 'phonon_modes']:
            raise Exception(f"Error: Unrecognised extract tag '{tag}'.")

    output_data = {}
    base_dir = os.path.dirname(file_path) or '.'

    # 1. Parse INFO.OUT for atomic masses & species counts
    # We need species counts to properly search for BEC files below.
    species_masses = []
    species_natoms = []

    if 'atomic_masses' in extract_list or 'born_charges' in extract_list or 'phonon_modes' in extract_list:
        with open(file_path, 'r') as f:
            lines = f.readlines()

        current_mass = None
        current_natoms = 0
        in_positions = False

        for line in lines:
            if line.startswith("Species :"):
                if current_mass is not None:
                    species_masses.append(current_mass)
                    species_natoms.append(current_natoms)
                current_mass = None
                current_natoms = 0
                in_positions = False
            elif "atomic mass" in line.lower():
                parts = line.split(':')
                if len(parts) > 1:
                    current_mass = float(parts[1].strip())
            elif "atomic positions" in line.lower():
                in_positions = True
            elif in_positions:
                strip_line = line.strip()
                # Stop counting when we hit an empty line or line that doesn't start with an integer index
                if strip_line == "" or not strip_line.split()[0].isdigit():
                    in_positions = False
                else:
                    current_natoms += 1

        if current_mass is not None:
            species_masses.append(current_mass)
            species_natoms.append(current_natoms)

        if 'atomic_masses' in extract_list:
            atomic_masses = []
            for m, c in zip(species_masses, species_natoms):
                atomic_masses.extend([m] * c)

            if atomic_masses:
                output_data['atomic_masses'] = atomic_masses
            else:
                raise Exception(f"Error: Could not extract atomic masses from '{file_path}'.")

    # 2. Parse Epsilon Static Tensor from EPSILON_ij.OUT files
    if 'epsilon_static' in extract_list:
        epsilon = np.zeros((3, 3), dtype=np.float64)
        found_eps = False

        for i in range(1, 4):
            for j in range(i, 4):
                eps_file = os.path.join(base_dir, f"EPSILON_{i}{j}.OUT")
                if os.path.exists(eps_file):
                    with open(eps_file, 'r') as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                parts = line.split()
                                # We want the static limit: ω = 0
                                if len(parts) >= 2 and float(parts[0]) == 0.0:
                                    val = float(parts[1])
                                    epsilon[i-1, j-1] = val
                                    epsilon[j-1, i-1] = val
                                    found_eps = True
                                    break
        if found_eps:
            output_data['epsilon_static'] = epsilon
        else:
            raise Exception(f"Error: Could not extract static dielectric tensor from EPSILON_ij.OUT files in '{base_dir}'.")

    # 3. Parse Born Effective Charges from BEC_SXX_AXXX_PX.OUT files
    if 'born_charges' in extract_list:
        bec_tensors = []
        # Species and Atoms are 1-indexed in ELK filenames
        for s, natoms in enumerate(species_natoms, start=1):
            for a in range(1, natoms + 1):
                tensor = np.zeros((3, 3), dtype=np.float64)
                for p in [1, 2, 3]:
                    bec_file = os.path.join(base_dir, f"BEC_S{s:02d}_A{a:03d}_P{p}.OUT")
                    if not os.path.exists(bec_file):
                        raise Exception(f"Error: Missing Born charge file '{bec_file}'.")

                    with open(bec_file, 'r') as f:
                        lines = [l.strip() for l in f.readlines() if l.strip()]
                        for line in lines:
                            if ':' in line and 'ip' in line:
                                val_str, ip_str = line.split(':')
                                val = float(val_str.strip())
                                ip = int(ip_str.split('=')[1].strip())
                                # Rows (ip) = Cartesian force direction, Cols (p) = Displacement direction
                                tensor[ip-1, p-1] = val
                bec_tensors.append(tensor)

        if bec_tensors:
            output_data['born_charges'] = bec_tensors
        else:
            raise Exception(f"Error: Could not extract Born effective charges from BEC files in '{base_dir}'.")

    # 4. Parse Dynamical Matrix / Phonon Modes
    if 'phonon_modes' in extract_list:
        dynmat_file = os.path.join(base_dir, 'DYNMAT.OUT')
        if os.path.exists(dynmat_file):
            with open(dynmat_file, 'r') as f:
                content = f.read()
        else:
            with open(file_path, 'r') as f:
                content = f.read()

        if "Phonon frequencies" in content or "Dynamical matrix" in content or "cm^-1" in content:
            frequencies = [[] for _ in range(4)]  # THz, rad/s, cm-1, meV
            eigenvectors = []

            # Extraction logic for frequencies in ELK output formatting
            freq_matches = re.findall(r":\0*\s*(-?\d+\.\d+)\s*cm\^-1", content)
            if freq_matches:
                cm1_freqs = [float(val) for val in freq_matches]

                # Conversions to other standard units
                thz_freqs = [f * 0.0299792458 for f in cm1_freqs]
                radthz_freqs = [f * 2.0 * math.pi for f in thz_freqs]
                mev_freqs = [f * 0.1239841984 for f in cm1_freqs]

                frequencies = [thz_freqs, radthz_freqs, cm1_freqs, mev_freqs]
                output_data['phonon_modes'] = (frequencies, eigenvectors)
        else:
            raise Exception(f"Error: Failed to extract phonon modes data.")

    # Final assertion check
    for tag in extract_list:
        if tag not in output_data:
            raise Exception(f"Error: Failed to extract data for tag '{tag}' from ELK output file '{file_path}'.")

    return output_data
