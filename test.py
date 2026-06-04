from train import RawPDBDataset



rawdataset = RawPDBDataset('/home/smileknight/flashdock/FlashFlowDock/processed_dir', pocket_representation='CA+', dist_cutoff=8.0)
print(len(rawdataset))
print(rawdataset[0])