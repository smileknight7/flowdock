import warnings
from typing import Union
from pathlib import Path
from itertools import accumulate
from argparse import Namespace

import numpy as np
import torch
import torch.nn as nn
from torch_scatter import scatter_mean

import utils.utils as utils
from utils.constants import atom_encoder, atom_decoder, aa_encoder, aa_decoder, \
    bond_encoder, bond_decoder, residue_encoder, residue_bond_encoder, \
    residue_decoder, residue_bond_decoder, aa_atom_index, aa_atom_mask
from datasets.dataset import ProcessedLigandPocketDataset, ClusteredDataset, get_wds
from datasets.data_utils import center_data, Residues, TensorDict
from model.flows import CoordICFM
from model.markov_bridge import UniformPriorMarkovBridge, MarginalPriorMarkovBridge
from model.dynamics_hetero import DynamicsHetero
from model.diffusion_utils import DistributionNodes
from datasets.molecule_builder import build_molecule


def set_default(namespace, key, default_val):
    val = vars(namespace).get(key, default_val)
    setattr(namespace, key, val)


class FlashFlow(nn.Module):
    def __init__(
            self,
            pocket_representation: str,
            train_params: Namespace,
            loss_params: Namespace,
            eval_params: Namespace,
            predictor_params: Namespace,
            simulation_params: Namespace,
            virtual_nodes: Union[list, None],
            flexible: bool = False,
            flexible_bb: bool = False,
            debug: bool = False,
            overfit: bool = False,
    ):
        super().__init__()

        set_default(train_params, "sharded_dataset", False)
        set_default(train_params, "sample_from_clusters", False)
        set_default(train_params, "lr_step_size", None)
        set_default(train_params, "lr_gamma", None)
        set_default(train_params, "gnina", None)
        set_default(loss_params, "lambda_x", 1.0)
        set_default(loss_params, "reduce", "mean")
        set_default(eval_params, "n_loss_per_sample", 1)
        set_default(eval_params, "n_sampling_steps", simulation_params.n_steps)
        set_default(predictor_params, "transform_sc_pred", False)
        set_default(predictor_params, "add_chi_as_feature", False)
        set_default(predictor_params, "augment_residue_sc", False)
        set_default(predictor_params, "augment_ligand_sc", False)
        set_default(predictor_params, "add_all_atom_diff", False)
        set_default(predictor_params, "angle_act_fn", None)
        set_default(simulation_params, "predict_confidence", False)
        set_default(simulation_params, "predict_final", False)
        set_default(simulation_params, "scheduler_chi", None)

        assert pocket_representation in {'side_chain_bead', 'CA+'}
        self.pocket_representation = pocket_representation

        self.virtual_nodes = virtual_nodes
        if self.virtual_nodes:
            self.add_virtual_min = virtual_nodes[0]
            self.add_virtual_max = virtual_nodes[1]

        # Training parameters
        self.datadir = train_params.datadir
        self.batch_size = train_params.batch_size
        self.lr = train_params.lr
        self.clip_grad = train_params.clip_grad
        if self.clip_grad:
            self.gradnorm_queue = utils.Queue()
            self.gradnorm_queue.add(3000)

        # Eval parameters
        self.eval_batch_size = eval_params.eval_batch_size
        self.sample_with_ground_truth_size = eval_params.sample_with_ground_truth_size
        self.n_eval_samples = eval_params.n_eval_samples

        # Feature encoders/decoders
        self.atom_encoder = atom_encoder
        self.atom_decoder = atom_decoder
        self.bond_encoder = bond_encoder
        self.bond_decoder = bond_decoder
        self.aa_encoder = aa_encoder
        self.aa_decoder = aa_decoder
        self.residue_encoder = residue_encoder
        self.residue_decoder = residue_decoder
        self.residue_bond_encoder = residue_bond_encoder
        self.residue_bond_decoder = residue_bond_decoder

        self.atom_nf = len(self.atom_decoder)
        self.residue_nf = len(self.aa_decoder)
        if self.pocket_representation == 'CA+':
            self.aa_atom_index = aa_atom_index
            self.n_atom_aa = max([x for aa in aa_atom_index.values() for x in aa.values()]) + 1
            self.residue_nf = (self.residue_nf, self.n_atom_aa)
        self.bond_nf = len(self.bond_decoder)
        self.pocket_bond_nf = len(self.residue_bond_decoder)
        self.x_dim = 3

        # Neural network
        self.dynamics = self._init_model(predictor_params)

        # Flow matching / Markov bridge modules
        self.module_x = CoordICFM(None)

        if simulation_params.prior_h == 'uniform':
            self.module_h = UniformPriorMarkovBridge(self.atom_nf, loss_type=loss_params.discrete_loss)
        elif simulation_params.prior_h == 'marginal':
            self.register_buffer('prior_h', self._get_categorical_prop('atom'))
            self.module_h = MarginalPriorMarkovBridge(self.atom_nf, self.prior_h, loss_type=loss_params.discrete_loss)

        if simulation_params.prior_e == 'uniform':
            self.module_e = UniformPriorMarkovBridge(self.bond_nf, loss_type=loss_params.discrete_loss)
        elif simulation_params.prior_e == 'marginal':
            self.register_buffer('prior_e', self._get_categorical_prop('bond'))
            self.module_e = MarginalPriorMarkovBridge(self.bond_nf, self.prior_e, loss_type=loss_params.discrete_loss)

        # Loss parameters
        self.loss_reduce = loss_params.reduce
        self.lambda_x = loss_params.lambda_x
        self.lambda_h = loss_params.lambda_h
        self.lambda_e = loss_params.lambda_e

        # Sampling
        self.T_sampling = eval_params.n_sampling_steps
        self.train_step_size = 1 / simulation_params.n_steps
        self.size_distribution = None

    def _init_model(self, pp):
        model_type = pp.backbone
        return DynamicsHetero(
            atom_nf=self.atom_nf,
            residue_nf=self.residue_nf,
            bond_dict=self.bond_encoder,
            pocket_bond_dict=self.residue_bond_encoder,
            model=model_type,
            num_rbf_time=pp.__dict__.get('num_rbf_time'),
            model_params=getattr(pp, model_type + '_params'),
            edge_cutoff_ligand=pp.edge_cutoff_ligand,
            edge_cutoff_pocket=pp.edge_cutoff_pocket,
            edge_cutoff_interaction=pp.edge_cutoff_interaction,
            predict_angles=False,
            predict_frames=False,
            add_cycle_counts=pp.cycle_counts,
            add_spectral_feat=pp.spectral_feat,
            add_nma_feat=False,
            reflection_equiv=pp.reflection_equivariant,
            d_max=pp.d_max,
            num_rbf_dist=pp.num_rbf,
            self_conditioning=pp.self_conditioning,
            augment_residue_sc=False,
            augment_ligand_sc=False,
            add_chi_as_feature=False,
            angle_act_fn=None,
            add_all_atom_diff=False,
            predict_confidence=False,
        )

    def _load_histogram(self, type):
        assert type in {"atom", "bond"}
        filename = 'ligand_type_histogram.npy' if type == 'atom' else 'ligand_bond_type_histogram.npy'
        hist_file = Path(self.datadir, filename)
        if not hist_file.exists():
            return None
        from datasets.data_utils import CategoricalDistribution
        encoder = self.atom_encoder if type == 'atom' else self.bond_encoder
        hist = np.load(hist_file, allow_pickle=True).item()
        return CategoricalDistribution(hist, encoder)

    def _get_categorical_prop(self, type):
        hist = self._load_histogram(type)
        encoder = self.atom_encoder if type == 'atom' else self.bond_encoder
        return torch.zeros(len(encoder)) * float("nan") if hist is None else torch.tensor(hist.p)

    def setup_sampling(self):
        candidates = [
            Path(self.datadir, 'size_distribution.npy'),
            Path('utils', 'size_distribution.npy'),
        ]
        for f in candidates:
            if f.exists():
                self.size_distribution = DistributionNodes(np.load(f).tolist())
                return

    @classmethod
    def load_from_checkpoint(cls, ckpt_path, map_location='cpu', **kwargs):
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        hparams = ckpt['hyper_parameters']
        model = cls(**hparams)
        state_dict = ckpt['state_dict']
        model.load_state_dict(state_dict, strict=False)
        return model

    def compute_loss(self, ligand, pocket, return_info=False):
        pocket = Residues(**pocket)
        ligand, pocket = center_data(ligand, pocket)
        if pocket['x'].numel() > 0:
            pocket_com = scatter_mean(pocket['x'], pocket['mask'], dim=0)
        else:
            pocket_com = scatter_mean(ligand['x'], ligand['mask'], dim=0)

        t = torch.rand(ligand['size'].size(0), device=ligand['x'].device).unsqueeze(-1)

        # For docking: only noise coordinates; atom types and bonds stay as ground truth
        z0_x = self.module_x.sample_z0(pocket_com, ligand['mask'])                              # 这里的z0_x是加上了口袋中心坐标pocket_com（但是这个其实几乎为0）
        zt_x = self.module_x.sample_zt(z0_x, ligand['x'], t, ligand['mask'])
        zt_h = ligand['one_hot']
        zt_e = ligand['bond_one_hot']

        if pocket['x'].numel() == 0:
            pocket.set_empty_v()

        pred_ligand, pred_residues = self.dynamics(
            zt_x, zt_h, ligand['mask'], pocket, t,
            bonds_ligand=(ligand['bonds'], zt_e), sc_transform={}
        )

        loss_x = self.module_x.compute_loss(pred_ligand['vel'], z0_x, ligand['x'], t, ligand['mask'], reduce=self.loss_reduce)      # 按向量场计算loss

        loss = self.lambda_x * loss_x
        loss = loss.mean(0)

        info = {
            'loss_x': loss_x.mean().item(),
        }
        return (loss, info) if return_info else loss

    def sample_zt_given_zs(self, zs_ligand, zs_pocket, s, t):
        pred_ligand, _ = self.dynamics(
            zs_ligand['x'], zs_ligand['h'], zs_ligand['mask'], zs_pocket, s,
            bonds_ligand=(zs_ligand['bonds'], zs_ligand['e']), sc_transform={}
        )

        zt_ligand = zs_ligand.copy()
        # Docking: only update coordinates, keep atom types and bonds fixed
        zt_ligand['x'] = self.module_x.sample_zt_given_zs(zs_ligand['x'], pred_ligand['vel'], s, t, zs_ligand['mask'])

        return zt_ligand, zs_pocket.copy()

    def simulate(self, ligand, pocket, timesteps, t_start, t_end=1.0, return_frames=1, progress=False):
        assert 0 < return_frames <= timesteps
        assert timesteps % return_frames == 0

        device = ligand['x'].device
        n_samples = len(pocket['size'])
        delta_t = (t_end - t_start) / timesteps

        out_ligand = {
            'x': torch.zeros((return_frames, len(ligand['mask']), self.x_dim), device=device),
            'h': torch.zeros((return_frames, len(ligand['mask']), self.atom_nf), device=device),
            'e': torch.zeros((return_frames, len(ligand['edge_mask']), self.bond_nf), device=device)
        }
        out_pocket = {
            'x': torch.zeros((return_frames, len(pocket['mask']), 3), device=device),
            'v': torch.zeros((return_frames, len(pocket['mask']), self.n_atom_aa, 3), device=device)
        }

        steps = torch.linspace(t_start, t_end - delta_t, timesteps)
        if progress:
            from tqdm import tqdm
            steps = tqdm(steps, desc='Denoising', leave=False)

        for i, t in enumerate(steps):
            t_array = torch.full((n_samples, 1), fill_value=t, device=device)
            ligand, pocket = self.sample_zt_given_zs(ligand, pocket, t_array, t_array + delta_t)

            if (i + 1) % (timesteps // return_frames) == 0:
                idx = (i + 1) // (timesteps // return_frames) - 1
                out_ligand['x'][idx] = ligand['x'].detach()
                out_ligand['h'][idx] = ligand['h'].detach()
                out_ligand['e'][idx] = ligand['e'].detach()
                if pocket['x'].numel() > 0:
                    out_pocket['x'][idx] = pocket['x'].detach()
                    out_pocket['v'][idx] = pocket['v'][:, :self.n_atom_aa, :].detach()

        out_ligand = {k: v.squeeze(0) for k, v in out_ligand.items()}
        out_pocket = {k: v.squeeze(0) for k, v in out_pocket.items()}
        return out_ligand, out_pocket

    def init_ligand(self, num_nodes_lig, pocket):
        device = pocket['x'].device
        n_samples = len(pocket['size'])
        lig_mask = utils.num_nodes_to_batch_mask(n_samples, num_nodes_lig, device)

        lig_bonds = torch.stack(torch.where(torch.triu(
            lig_mask[:, None] == lig_mask[None, :], diagonal=1)), dim=0)
        lig_edge_mask = lig_mask[lig_bonds[0]]

        pocket_com = scatter_mean(pocket['x'], pocket['mask'], dim=0)
        z0_x = self.module_x.sample_z0(pocket_com, lig_mask)
        z0_h = self.module_h.sample_z0(lig_mask)
        z0_e = self.module_e.sample_z0(lig_edge_mask)

        return TensorDict(**{
            'x': z0_x, 'h': z0_h, 'e': z0_e, 'mask': lig_mask,
            'bonds': lig_bonds, 'edge_mask': lig_edge_mask
        })

    def init_ligand_dock(self, ligand_data, pocket):
        """Initialize ligand for docking: noise only coordinates, keep atom types and bonds."""
        device = pocket['x'].device
        pocket_com = scatter_mean(pocket['x'], pocket['mask'], dim=0)
        z0_x = self.module_x.sample_z0(pocket_com, ligand_data['mask'])

        return TensorDict(**{
            'x': z0_x,
            'h': ligand_data['one_hot'],
            'e': ligand_data['bond_one_hot'],
            'mask': ligand_data['mask'],
            'bonds': ligand_data['bonds'],
            'edge_mask': ligand_data['bond_mask'],
        })

    def init_pocket(self, pocket):
        if pocket['x'].numel() == 0:
            pocket.set_empty_v()
        return pocket

    def parse_num_nodes_spec(self, batch, spec=None):
        if spec == "2d_histogram" or spec is None:
            assert "pocket" in batch
            num_nodes = self.size_distribution.sample_conditional(n1=None, n2=batch['pocket']['size'])
            num_nodes[num_nodes < 2] = 2
        elif isinstance(spec, (int, torch.Tensor)):
            num_nodes = spec
        elif spec == "ground_truth":
            assert "ligand" in batch
            num_nodes = batch['ligand']['size']
        elif isinstance(spec, str) and spec.startswith("uniform"):
            assert "pocket" in batch
            left, right = map(int, spec.split("_")[1:])
            shape = batch['pocket']['size'].shape
            num_nodes = torch.randint(left, right + 1, shape, dtype=torch.long)
        else:
            raise NotImplementedError(f"Invalid size specification {spec}")

        if self.virtual_nodes:
            num_nodes += self.add_virtual_max
        return num_nodes

    @torch.no_grad()
    def sample(self, data, n_samples, num_nodes=None, timesteps=None, progress=False):
        from datasets.data_utils import repeat_items
        data['pocket'] = Residues(**data['pocket'])
        timesteps = self.T_sampling if timesteps is None else timesteps

        if len(data['pocket']['x']) > 0:
            pocket = repeat_items(data['pocket'], n_samples)
        else:
            pocket = Residues(**{key: value for key, value in data['pocket'].items()})
            pocket['name'] = pocket['name'] * n_samples
            pocket['size'] = pocket['size'].repeat(n_samples)
            pocket['n_bonds'] = pocket['n_bonds'].repeat(n_samples)

        _ligand = repeat_items(data['ligand'], n_samples)
        batch = {"ligand": _ligand, "pocket": pocket}
        num_nodes = self.parse_num_nodes_spec(batch, spec=num_nodes)

        if pocket['x'].numel() > 0:
            ligand = self.init_ligand(num_nodes, pocket)
        else:
            ligand = self.init_ligand(num_nodes, _ligand)
        pocket = self.init_pocket(pocket)

        if timesteps == 0:
            rdmols = [build_molecule(coords=m['x'], atom_types=m['h'].argmax(1),
                bonds=m['bonds'], bond_types=m['e'].argmax(1),
                atom_decoder=self.atom_decoder, bond_decoder=self.bond_decoder)
                for m in utils.split_entity(ligand.detach().cpu())]
            return rdmols, [], _ligand['name']

        out_tensors_ligand, out_tensors_pocket = self.simulate(
            ligand, pocket, timesteps, 0.0, 1.0, progress=progress)

        x = out_tensors_ligand['x'].detach().cpu()
        ligand_type = out_tensors_ligand['h'].argmax(1).detach().cpu()
        edge_type = out_tensors_ligand['e'].argmax(1).detach().cpu()
        lig_mask = ligand['mask'].detach().cpu()
        lig_bonds = ligand['bonds'].detach().cpu()
        lig_edge_mask = ligand['edge_mask'].detach().cpu()
        sizes = torch.unique(ligand['mask'], return_counts=True)[1].tolist()
        offsets = list(accumulate(sizes[:-1], initial=0))
        mol_kwargs = {
            'coords': utils.batch_to_list(x, lig_mask),
            'atom_types': utils.batch_to_list(ligand_type, lig_mask),
            'bonds': utils.batch_to_list_for_indices(lig_bonds, lig_edge_mask, offsets),
            'bond_types': utils.batch_to_list(edge_type, lig_edge_mask)
        }
        mol_kwargs = [{k: v[i] for k, v in mol_kwargs.items()} for i in range(len(mol_kwargs['coords']))]

        rdmols = [build_molecule(**m, atom_decoder=self.atom_decoder, bond_decoder=self.bond_decoder) for m in mol_kwargs]

        return rdmols, [], _ligand['name']

    @torch.no_grad()
    def sample_dock(self, data, n_samples, timesteps=None, progress=False):
        """Docking: predict binding pose for an existing molecule."""
        from datasets.data_utils import repeat_items
        data['pocket'] = Residues(**data['pocket'])
        timesteps = self.T_sampling if timesteps is None else timesteps

        pocket = repeat_items(data['pocket'], n_samples)
        _ligand = repeat_items(data['ligand'], n_samples)

        # Center data
        pocket_com = scatter_mean(pocket['x'], pocket['mask'], dim=0)
        pocket['x'] = pocket['x'] - pocket_com[pocket['mask']]
        if 'fixed_coord' in pocket:
            pocket['fixed_coord'] = pocket['fixed_coord'] - pocket_com[pocket['mask']].unsqueeze(1)

        pocket = self.init_pocket(pocket)

        # Initialize: noise coordinates, keep atom types and bonds from input molecule
        ligand = self.init_ligand_dock(_ligand, pocket)

        out_tensors_ligand, out_tensors_pocket = self.simulate(
            ligand, pocket, timesteps, 0.0, 1.0, progress=progress)

        # Shift coordinates back
        x = out_tensors_ligand['x'].detach().cpu()
        pocket_com_cpu = pocket_com.detach().cpu()
        lig_mask = ligand['mask'].detach().cpu()
        x = x + pocket_com_cpu[lig_mask]

        ligand_type = out_tensors_ligand['h'].argmax(1).detach().cpu()
        edge_type = out_tensors_ligand['e'].argmax(1).detach().cpu()
        lig_bonds = ligand['bonds'].detach().cpu()
        lig_edge_mask = ligand['edge_mask'].detach().cpu()
        sizes = torch.unique(lig_mask, return_counts=True)[1].tolist()
        offsets = list(accumulate(sizes[:-1], initial=0))
        mol_kwargs = {
            'coords': utils.batch_to_list(x, lig_mask),
            'atom_types': utils.batch_to_list(ligand_type, lig_mask),
            'bonds': utils.batch_to_list_for_indices(lig_bonds, lig_edge_mask, offsets),
            'bond_types': utils.batch_to_list(edge_type, lig_edge_mask)
        }
        mol_kwargs = [{k: v[i] for k, v in mol_kwargs.items()} for i in range(len(mol_kwargs['coords']))]

        rdmols = [build_molecule(**m, atom_decoder=self.atom_decoder, bond_decoder=self.bond_decoder) for m in mol_kwargs]

        return rdmols, [], _ligand['name']
