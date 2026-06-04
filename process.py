from pathlib import Path

import torch
from Bio.PDB import PDBParser
from rdkit import Chem

from datasets.data_utils import process_raw_pair


def load_ligand_from_sdf(ligand_path):
    supplier = Chem.SDMolSupplier(str(ligand_path), sanitize=False, removeHs=False)
    rdmol = supplier[0] if supplier and len(supplier) > 0 else None
    if rdmol is None:
        raise ValueError(f"Failed to read ligand: {ligand_path}")

    try:
        Chem.SanitizeMol(rdmol)
    except Exception:
        pass

    return rdmol


def process_raw_data(data_dir, processed_dir, dist_cutoff, pocket_representation, max_items=1):
    data_dir = Path(data_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    failed_list = []
    pdb_parser = PDBParser(QUIET=True)

    complex_dirs = sorted(path for path in data_dir.iterdir() if path.is_dir())
    if max_items is not None:
        complex_dirs = complex_dirs[:max_items]

    for complex_dir in complex_dirs:
        pdbid = complex_dir.name
        protein_path = complex_dir / f"{pdbid}_protein.pdb"
        ligand_path = complex_dir / f"{pdbid}_ligand.sdf"

        try:
            if not protein_path.exists():
                raise FileNotFoundError(protein_path)
            if not ligand_path.exists():
                raise FileNotFoundError(ligand_path)

            rdmol = load_ligand_from_sdf(ligand_path)
            model = pdb_parser.get_structure("", str(protein_path))[0]

            ligand, pocket = process_raw_pair(
                model,
                rdmol,
                dist_cutoff=dist_cutoff,
                pocket_representation=pocket_representation,
                compute_nerf_params=True,
                nma_input=None,
            )

            torch.save(
                {"ligand": ligand, "pocket": pocket},
                processed_dir / f"{pdbid}.pt",
            )
            print(f"Processed {pdbid}")

        except Exception as exc:
            failed_list.append(pdbid)
            print(f"Failed {pdbid}: {exc}")

    failed_path = processed_dir / "failed.txt"
    failed_path.write_text("\n".join(failed_list))
    print(f"Finished. Failed: {len(failed_list)}")

    return failed_list


if __name__ == "__main__":
    data_dir = "/home/smileknight/data/pdbbind_other/v2020-other-PL"
    processed_dir = "/home/smileknight/flashdock/FlashFlowDock/processed_dir"
    dist_cutoff = 8.0
    pocket_representation = "CA+"

    process_raw_data(
        data_dir,
        processed_dir,
        dist_cutoff,
        pocket_representation,
        max_items=10,
    )
