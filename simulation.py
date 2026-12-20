"""One synthetic MRI fixture and illustrative score maps in canonical MNI space."""
import numpy as np
import torch


class DemoCase:
    def __init__(self, grid, grayscale, brain):
        self.brain = brain
        self.xyz = grid.world_coordinates().astype(np.float32)
        self.focus = grid.world_to_voxel([26, -12, 28]).round().astype(int).tolist()
        # Fixed low-signal focus in the reference volume, independent of the form.
        x, y, z = np.moveaxis(self.xyz, -1, 0)
        core = ((x - 26 + 0.24 * (z - 28)) / 7) ** 2
        core += ((y + 12) / 10) ** 2 + ((z - 28) / 12) ** 2
        extension = ((x - 30) / 6) ** 2 + ((y + 17) / 6) ** 2 + ((z - 22) / 7) ** 2
        focus = np.clip((1.2 - np.minimum(core, extension)) / 0.55, 0, 1)
        self.mri = np.rint(grayscale * (1 - 0.7 * focus)).astype(np.uint8)

    def maps(self, scores, prior, model):
        # This synthetic field illustrates the score controls. It uses neither
        # the MRI signal nor the rule-based prior to construct the first map.
        numeric = {k: v if isinstance(v, (int, float)) else 0 for k, v in scores.items()}
        total = sum(numeric.values())
        if total == 0:
            empty = np.zeros(self.brain.shape, dtype=np.uint8)
            return empty, empty
        left = numeric['5a'] + numeric['6a']
        right = numeric['5b'] + numeric['6b']
        x, y, z = np.moveaxis(self.xyz, -1, 0)
        spread = 1 + min(total, 20) / 30
        horizontal = np.abs(x) if left == right else (x if left > right else -x)
        distance = ((horizontal - 30) / 9) ** 2 + ((y + 9) / 13) ** 2 + ((z - 30) / 15) ** 2
        logits = torch.from_numpy(1.1 + 0.06 * total - distance / spread ** 2)
        with torch.inference_mode():
            fused = model.fuse(logits, torch.from_numpy(prior.astype(np.float32)))
            data_map = torch.round(logits.sigmoid() * 255).byte().numpy()
            fusion_map = torch.round(fused.sigmoid() * 255).byte().numpy()
        data_map[~self.brain] = 0
        fusion_map[~self.brain] = 0
        return data_map, fusion_map
