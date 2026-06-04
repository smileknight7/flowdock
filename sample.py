import argparse
import warnings
from Bio.PDB import PDBParser
from pathlib import Path
from rdkit import Chem
from torch.utils.data import DataLoader
from functools import partial
import torch

warnings.filterwarnings("ignore")

from model.flashflow import FlashFlow
from datasets.dataset import ProcessedLigandPocketDataset
from datasets.data_utils import TensorDict, process_raw_pair, prepare_ligand
from utils.constants import atom_encoder, bond_encoder
import utils.utils as utils
from tqdm import tqdm


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--protein', type=str, required=True)
    p.add_argument('--ref_ligand', type=str, required=True,
                   help='Reference ligand to define binding pocket')
    p.add_argument('--dock_mol', type=str, required=True,
                   help='Molecule to dock (SDF file)')
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--output_dir', type=str, default='test/docked_mols')
    p.add_argument('--n_samples', type=int, default=10)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--pocket_distance_cutoff', type=float, default=8.0)
    p.add_argument('--n_steps', type=int, default=None)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--datadir', type=Path, default=Path('utils'))
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    utils.set_deterministic(seed=args.seed)
    utils.disable_rdkit_logging()

    if args.device is None:
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {args.device}")

    args.batch_size = min(args.batch_size, args.n_samples)

    model = FlashFlow.load_from_checkpoint(args.checkpoint, map_location=args.device)
    if args.datadir is not None and args.datadir.exists():
        model.datadir = args.datadir
    model.setup_sampling()
    model.eval().to(args.device)
    if args.n_steps is not None:
        model.T_sampling = args.n_steps

    # Load protein and extract pocket using reference ligand
    pdb_model = PDBParser(QUIET=True).get_structure('', args.protein)[0]
    ref_mol = Chem.SDMolSupplier(str(args.ref_ligand))[0]

    _, pocket = process_raw_pair(
        pdb_model, ref_mol,
        dist_cutoff=args.pocket_distance_cutoff,
        pocket_representation=model.pocket_representation,
        compute_nerf_params=True,
        nma_input=None
    )

    # Load molecule to dock
    dock_mol = Chem.SDMolSupplier(str(args.dock_mol))[0]
    ligand = prepare_ligand(dock_mol, atom_encoder, bond_encoder)
    ligand['name'] = 'dock_mol'
    ligand['size'] = ligand['size'].item()
    ligand['n_bonds'] = ligand['n_bonds'].item()
    pocket['size'] = pocket['size'].item()
    pocket['n_bonds'] = pocket['n_bonds'].item()

    dataset = [{'ligand': ligand, 'pocket': pocket} for _ in range(args.batch_size)]
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=args.batch_size,
        collate_fn=partial(ProcessedLigandPocketDataset.collate_fn, ligand_transform=None),
        pin_memory=False
    )

    sampled_molecules = []
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    print(f'Docking {args.n_samples} poses...')

    with torch.no_grad():
        batch_idx = 0
        while len(sampled_molecules) < args.n_samples:
            for data in dataloader:
                batch_idx += 1
                print(f'\n[Batch {batch_idx}]')
                new_data = {
                    'ligand': TensorDict(**data['ligand']).to(args.device),
                    'pocket': TensorDict(**data['pocket']).to(args.device),
                }
                rdmols, _, _ = model.sample_dock(
                    new_data, n_samples=1, timesteps=args.n_steps,
                    progress=True)
                sampled_molecules.extend(rdmols)
                print(f'  Docked {len(sampled_molecules)}/{args.n_samples} poses')
                if len(sampled_molecules) >= args.n_samples:
                    break

    sampled_molecules = sampled_molecules[:args.n_samples]
    for i, mol in enumerate(sampled_molecules):
        utils.write_sdf_file(str(outdir / f'{i}.sdf'), [mol])
    print(f'Saved {len(sampled_molecules)} docked poses to {outdir}/')
