import argparse
import os
import warnings
import torch
import numpy as np
# from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
from functools import partial
from Bio.PDB import PDBParser
from rdkit import Chem

from model.flashflow import FlashFlow
from datasets.dataset import ProcessedLigandPocketDataset
from datasets.data_utils import TensorDict, Residues, process_raw_pair
import utils.utils as utils


def extract_ligand_from_pdb(pdb_path):
    """Extract the UNK ligand from a PDB file as an RDKit mol."""
    with open(pdb_path) as f:
        lines = f.readlines()
    unk_lines = [l for l in lines if l.startswith('HETATM') and l[17:20].strip() == 'UNK']
    if not unk_lines:
        return None
    pdb_block = ''.join(unk_lines) + 'END\n'
    mol = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=False)
    if mol is None or mol.GetNumAtoms() < 2:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    return mol


class RawPDBDataset(Dataset):
    """Dataset that loads protein-ligand pairs from raw PDB files.
     data_dir , pocket_representation , dist_cutoff 
    """
    
    def __init__(self, data_dir, pocket_representation='CA+',
                 dist_cutoff=8.0):
        self.pocket_representation = pocket_representation
        self.dist_cutoff = dist_cutoff
        self.parser = PDBParser(QUIET=True)
        self.items = []

        data_files = sorted(Path(data_dir).glob('*.pt'))
        print('Loading data', len(data_files))
        import ipdb; ipdb.set_trace()   
        for pt_path in data_files:
            data = torch.load(pt_path, map_location="cpu", weights_only=True)
            ligand = data['ligand']
            pocket = data['pocket']
            self.items.append({'ligand': ligand, 'pocket': pocket})
            # Convert size/n_bonds to scalar for collate_entity
            ligand['size'] = ligand['size'].item()
            ligand['n_bonds'] = ligand['n_bonds'].item()
            pocket['size'] = pocket['size'].item()
            pocket['n_bonds'] = pocket['n_bonds'].item()
            ligand['name'] = pt_path.stem
            pocket['name'] = pt_path.stem
            self.items.append({'ligand': ligand, 'pocket': pocket})

        print(f'Successfully loaded {len(self.items)} pairs')

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


if __name__ == "__main__":
    warnings.filterwarnings("ignore")

    p = argparse.ArgumentParser()
    p.add_argument('--datadir', type=str, required=True)
    p.add_argument('--logdir', type=str, default='./logs')
    p.add_argument('--checkpoint', type=str, default=None)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--clip_grad', type=float, default=10.0)
    p.add_argument('--val_ratio', type=float, default=0.1)
    p.add_argument('--val_freq', type=int, default=5)
    args = p.parse_args()

    utils.set_deterministic(seed=args.seed)
    utils.disable_rdkit_logging()
    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")

    os.makedirs(args.logdir, exist_ok=True)
    ckpt_dir = os.path.join(args.logdir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)

    # Build default hyper_parameters (matches FlashFlow architecture)
    def default_hparams(datadir):
        from argparse import Namespace
        return dict(
            pocket_representation='CA+',
            train_params=Namespace(
                logdir='./runs', datadir=datadir, enable_progress_bar=True,
                num_sanity_val_steps=0, batch_size=64, accumulate_grad_batches=2,
                lr=0.0005, n_epochs=1000, num_workers=0, gpus=1, clip_grad=True,
                gnina='gnina', sample_from_clusters=False, sharded_dataset=False,
                lr_step_size=None, lr_gamma=None),
            loss_params=Namespace(
                discrete_loss='VLB', lambda_x=1.0, lambda_h=50.0, lambda_e=50.0,
                lambda_chi=None, lambda_trans=None, lambda_rot=None, lambda_clash=None,
                timestep_weights=None, reduce='mean', regularize_uncertainty=None),
            eval_params=Namespace(
                eval_epochs=100, n_eval_samples=4, n_sampling_steps=500,
                eval_batch_size=16, visualize_sample_epoch=1, n_visualize_samples=100,
                visualize_chain_epoch=1, keep_frames=100,
                sample_with_ground_truth_size=True, outdir=Path('./outputs'),
                n_loss_per_sample=1),
            predictor_params=Namespace(
                heterogeneous_graph=True, backbone='gvp', num_rbf_time=16,
                edge_cutoff_ligand=None, edge_cutoff_pocket=10.0,
                edge_cutoff_interaction=10.0, cycle_counts=True, spectral_feat=False,
                reflection_equivariant=False, num_rbf=16, d_max=15.0,
                self_conditioning=True, augment_residue_sc=False,
                augment_ligand_sc=False, normal_modes=False,
                add_chi_as_feature=False, angle_act_fn=None, add_all_atom_diff=False,
                gvp_params=Namespace(n_layers=5, node_h_dim=[128, 32],
                                     edge_h_dim=[128, 32], dropout=0.0,
                                     vector_gate=True),
                transform_sc_pred=False),
            simulation_params=Namespace(
                n_steps=5000, prior_h='marginal', prior_e='uniform',
                predict_final=False, predict_confidence=False, scheduler_chi=None),
            virtual_nodes=[0, 10],
            flexible=False, flexible_bb=False, debug=False, overfit=False,
        )

    if args.checkpoint:
        # Finetune from existing checkpoint
        ckpt_data = torch.load(args.checkpoint, map_location=device, weights_only=False)
        hparams = ckpt_data['hyper_parameters']
        model = FlashFlow(**hparams)
        model.load_state_dict(ckpt_data['state_dict'], strict=False)
        print(f"Loaded checkpoint from {args.checkpoint}")
    else:
        # Train from scratch with default config
        hparams = default_hparams(args.datadir)
        model = FlashFlow(**hparams)
        print("Initialized model from scratch")

    model = model.to(device)

    # Load raw PDB data
    dataset = RawPDBDataset(
        args.datadir,
        pocket_representation=model.pocket_representation,
        dist_cutoff=8.0
    )

    # Docking mode: no need to compute atom type prior

    # Split into train/val
    n_val = max(1, int(len(dataset) * args.val_ratio))
    n_train = len(dataset) - n_val
    train_dataset, val_dataset = random_split(dataset, [n_train, n_val])

    collate_fn = partial(ProcessedLigandPocketDataset.collate_fn, ligand_transform=None)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=False)
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=False)

    optimizer = torch.optim.AdamW(params=model.parameters(), lr=args.lr, amsgrad=True, weight_decay=1e-12)
    writer = SummaryWriter(log_dir=args.logdir)

    global_step = 0
    best_val_loss = float('inf')

    for epoch in range(args.epochs):
        model.train()
        print(f"\n=== Epoch {epoch}/{args.epochs} ===")

        for batch_idx, data in enumerate(train_loader):
            ligand = TensorDict(**data['ligand']).to(device)
            pocket = data['pocket']
            pocket = {k: v.to(device) if torch.is_tensor(v) else v for k, v in pocket.items()}

            optimizer.zero_grad()
            try:
                loss, info = model.compute_loss(ligand, pocket, return_info=True)
            except RuntimeError as e:
                if 'out of memory' in str(e):
                    print('OOM, skipping batch')
                    torch.cuda.empty_cache()
                    continue
                raise

            loss.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            optimizer.step()

            writer.add_scalar('train/loss', loss.item(), global_step)
            for k, v in info.items():
                writer.add_scalar(f'train/{k}', v, global_step)

            print(f"  step {global_step}: loss={loss.item():.4f} "
                  f"(x={info['loss_x']:.4f})")
            global_step += 1

        # Validation (keep model in train mode to avoid self-conditioning assert,
        # torch.no_grad() is sufficient for disabling gradient computation)
        if epoch % args.val_freq == 0:
            val_losses = []
            with torch.no_grad():
                for data in val_loader:
                    ligand = TensorDict(**data['ligand']).to(device)
                    pocket = {k: v.to(device) if torch.is_tensor(v) else v for k, v in data['pocket'].items()}
                    loss, _ = model.compute_loss(ligand, pocket, return_info=True)
                    val_losses.append(loss.item())

            avg_val = sum(val_losses) / max(len(val_losses), 1)
            writer.add_scalar('val/loss', avg_val, epoch)
            print(f"  val_loss={avg_val:.4f}")

        # Save checkpoint (compatible with FlashFlow.load_from_checkpoint)
        ckpt = {
            'epoch': epoch,
            'global_step': global_step,
            'hyper_parameters': hparams,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
        }
        torch.save(ckpt, os.path.join(ckpt_dir, 'last.ckpt'))
        if epoch % args.val_freq == 0 and avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(ckpt, os.path.join(ckpt_dir, 'best.ckpt'))

    writer.close()
    print("Training completed!")
