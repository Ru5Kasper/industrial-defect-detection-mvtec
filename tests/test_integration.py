"""Integration checks for saved PaDiM statistics and PatchCore visual output."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from src.padim import PaDiM
from src import evaluate_patchcore as cli


class TinySamples(Dataset):
    def __init__(self, root='', category='', size=8, train=False):
        self.root, self.train = Path(root), train
    def __len__(self):
        return 2 if self.train else 4
    def __getitem__(self, index):
        defect = 'good' if index >= 2 else 'scratch'
        return dict(image=torch.full((3, 8, 8), (index+1)*0.1),
                    mask=torch.full((1, 8, 8), int(defect!='good'), dtype=torch.uint8),
                    label=int(defect!='good'), defect_type=defect,
                    path=str(self.root/'toy'/'test'/defect/f'{index%2:03d}.png'))


class DummyModel:
    def eval(self):
        return self
    def predict(self, images):
        return images[:, 0, 0, 0], images[:, :1]


class IntegrationTest(unittest.TestCase):
    def test_padim_saved_statistics_with_same_backbone(self):
        torch.manual_seed(7)
        model = PaDiM(embedding_dim=8, pretrained=False)
        samples = [{'image': torch.rand(3, 64, 64)} for _ in range(4)]
        loader = DataLoader(samples, batch_size=2)
        model.fit(loader, seed=42)
        model.calibrate_threshold(loader)
        inputs = samples[0]['image'].unsqueeze(0)
        scores, maps = model.score(inputs)
        self.assertEqual(tuple(maps.shape), (1, 64, 64))
        self.assertTrue(torch.isfinite(maps).all())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'statistics.npz'
            model.save(path)
            torch.manual_seed(7)  # random backbone is only used by this offline test
            restored = PaDiM(embedding_dim=8, pretrained=False)
            restored.load(path)
            self.assertTrue(torch.allclose(restored.score(inputs)[0], scores))

    def test_patchcore_visualization_uses_global_indices_and_unique_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            for batch_size in (1, 2, 3):
                with self.subTest(batch_size=batch_size):
                    output = Path(temporary)/str(batch_size)
                    config = dict(dataset=dict(categories=['toy'], image_size=8), model={}, training={},
                                  evaluation=dict(results_dir=str(output), batch_size=batch_size))
                    captures = []
                    def save(fig, path, **kwargs):
                        captures.append((Path(path).name, np.asarray(fig.axes[0].images[0].get_array()),
                                         np.asarray(fig.axes[2].images[0].get_array())))
                    with patch('sys.argv', ['test', '--data-root', temporary]), \
                         patch.object(cli.yaml, 'safe_load', return_value=config), \
                         patch.object(cli, 'MVTecPatchDataset', TinySamples), \
                         patch.object(cli.PatchCore, 'load', return_value=DummyModel()), \
                         patch.object(cli, 'evaluate', return_value=dict(image_auroc=.5, pixel_auroc=.5, aupro=.5)), \
                         patch.object(cli.plt.Figure, 'savefig', save):
                        cli.main()
                    self.assertEqual(len(captures), 2)
                    self.assertEqual(len({item[0] for item in captures}), 2)
                    for name, rgb, anomaly in captures:
                        value = .3 if '_good_' in name else .1
                        self.assertTrue(np.allclose(rgb[0, 0], np.array(cli.MEAN)+value*np.array(cli.STD)))
                        self.assertTrue(np.allclose(anomaly, value))
                    with (output/'patchcore_per_image.csv').open() as source:
                        self.assertEqual(len(list(csv.DictReader(source))), 4)
