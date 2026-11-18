"""RSAR's DOTA annotations with the actual mixed JPG/PNG/BMP image filenames."""

from pathlib import Path
from mmrotate.datasets.builder import ROTATED_DATASETS
from mmrotate.datasets.dota import DOTADataset


@ROTATED_DATASETS.register_module()
class RSARDataset(DOTADataset):
    CLASSES = ("ship", "aircraft", "car", "tank", "bridge", "harbor")
    PALETTE = [
        (220, 120, 60),
        (220, 220, 60),
        (220, 20, 120),
        (220, 20, 220),
        (220, 20, 0),
        (220, 120, 0),
    ]

    def load_annotations(self, ann_folder):
        images = {}
        for path in Path(self.img_prefix).iterdir():
            if not path.is_file() or path.suffix.lower() not in {
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
            }:
                continue
            if path.stem in images:
                raise ValueError("Ambiguous image stem: " + path.stem)
            images[path.stem] = path.name
        infos = super().load_annotations(ann_folder)
        if not infos:
            raise ValueError("No RSAR annotations found: " + str(ann_folder))
        for info in infos:
            stem = Path(info["filename"]).stem
            if stem not in images:
                raise FileNotFoundError("Missing RSAR image: " + stem)
            info["filename"] = images[stem]
        return infos
