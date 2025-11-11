import torch
from xml.etree import ElementTree as ET
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2
from pathlib import Path
import glob
import numpy as np
from PIL import Image
import torchvision
from torchvision.models import ResNet50_Weights
from tqdm.notebook import tqdm
from torch import nn
import shutil
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def get_xml_data(image_name, root, class_dict, xml_prefix="/xmls/"):
    # get smth like ZZZ/YYY/XXXXXX.jpg -> XXXXXX
    filename = image_name.split("/")[-1].split(".")[0]
    # read xml
    tree = ET.parse(str(root) + xml_prefix + filename + ".xml")
    treeroot = tree.getroot()
    # iterate over bboxes
    bboxes = []
    for member in treeroot.findall("object"):

        res = [
            int(member.find('bndbox/xmin').text),
            int(member.find('bndbox/ymin').text),
            int(member.find('bndbox/xmax').text),
            int(member.find('bndbox/ymax').text),
            class_dict[member.find('name').text]
        ]

        bboxes.append(res)


    return bboxes


class PascalDataset(torch.utils.data.Dataset):
    def __init__(self, *, transform, root="dataset", train=True, seed=42):
        self.root = Path(root)
        self.transform = transform

        assert self.root.is_dir(), f"No data at `{root}`"

        self.filenames = np.array(glob.glob(root + "/images/*"))
        with open(str(self.root) + "/class_dict", "r") as f:
            self.class_dict = eval(f.readline())

        self.class_dict_inv = {v: k for k, v in self.class_dict.items()}


        np.random.seed(seed)
        permutation = np.random.permutation(len(self.filenames))

        # Train/test split
        if train:
            self.filenames = self.filenames[
                permutation[: int(len(self.filenames) * 0.9)]
            ].tolist()
        else:
            self.filenames = self.filenames[
                permutation[int(len(self.filenames) * 0.9) :]
            ].tolist()

    def __getitem__(self, idx):
        # Нужно обладая файлнеймом подгрузить картинку и бибоксы, функцию для подгрузки бибоксов вы дописали выше :)
        fname = self.filenames[idx]
        image = Image.open(fname).convert("RGB") # Open image and convert to RGB
        image = np.array(image) # Convert PIL Image to NumPy array
        bboxes = get_xml_data(fname, self.root, self.class_dict)

        # transform будут объявлены ниже за вас
        # Но библиотека привередлива к формату данных на входе, внимательно прочтите прошлую клеточку
        return self.transform(image=image, bboxes=bboxes), fname

    def __get_raw_item__(self, idx):
        fname = self.filenames[idx]
        return fname, get_xml_data(fname, self.root, self.class_dict)

    def __len__(self):

        return len(self.filenames)


def collate_fn(batches, downsample=32, B=2, C=3):
    """
    Collates a batch for YOLO-style detection.
    Assumes:
      - images are (C, H, W)
      - bboxes are list of [xmin, ymin, xmax, ymax, class_id] in **pixels**
      - downsample = cell size in pixels (e.g. 32)
    """
    batch, fnames = zip(*batches)
    imgs = torch.stack([sample['image'] for sample in batch])
    batch_size = len(batch)
    _, H, W = imgs.shape[1:]

    S = H // downsample  # e.g. 512 // 32 = 16
    target = torch.zeros(batch_size, S, S, 5 * B + C)

    for batch_idx, sample in enumerate(batch):
        bboxes = sample['bboxes']  # list of [xmin, ymin, xmax, ymax, cls]
        if len(bboxes) == 0:
            continue

        boxes = torch.tensor(bboxes)  # (N, 5)
        xmin, ymin, xmax, ymax, classes = boxes.T

        cx = (xmin + xmax) / 2
        cy = (ymin + ymax) / 2
        bw = xmax - xmin
        bh = ymax - ymin

        # Grid cell
        cell_w = W / S
        cell_h = H / S

        col_idx = (cx // cell_w).long()   # i
        row_idx = (cy // cell_h).long()   # j

        xc = (cx % cell_w) / cell_w
        yc = (cy % cell_h) / cell_h
        w_norm = bw / W
        h_norm = bh / H

        # Write to correct position
        for n in range(len(bboxes)):
            i = col_idx[n].item()
            j = row_idx[n].item()
            cls = int(classes[n].item())

            if i >= S or j >= S or i < 0 or j < 0:
                continue  # out of bounds

            for k in range(B):
                base = 5 * k
                target[batch_idx, j, i, base + 0] = xc[n]
                target[batch_idx, j, i, base + 1] = yc[n]
                target[batch_idx, j, i, base + 2] = w_norm[n].sqrt()
                target[batch_idx, j, i, base + 3] = h_norm[n].sqrt()
                target[batch_idx, j, i, base + 4] = 1

            # One-hot class
            target[batch_idx, j, i, 5 * B + cls] = 1.0

    return {'image': imgs, 'target': target, "fname": fnames}


def decode_prediction(
        preds,
        img_size=(512, 512),  # (H, W) of input image
        downsample=32,
        conf_thresh=0.1,
        nms_iou_thresh=0.4,
        num_classes=3,
):
    """
    preds : (B, 8, grid_h, grid_w)   – raw model output
    Returns list[B] of (N, 7): [xmin, ymin, xmax, ymax, score, class_id, class_prob]
    """
    B, C, grid_h, grid_w = preds.shape
    assert C == 5 + num_classes, f"Expected {5 + num_classes} channels, got {C}"

    H, W = img_size
    assert H % downsample == 0 and W % downsample == 0
    assert grid_h == H // downsample and grid_w == W // downsample

    device = preds.device

    # ------------------------------------------------------------------
    # 1. Reshape + activations
    # ------------------------------------------------------------------
    preds = preds.permute(0, 2, 3, 1).contiguous()  # (B, gh, gw, 8)

    x_rel = torch.sigmoid(preds[..., 0])  # (B, gh, gw)
    y_rel = torch.sigmoid(preds[..., 1])
    w_pred = preds[..., 2].clamp(min=1e-6)  # raw w (0-1)
    h_pred = preds[..., 3].clamp(min=1e-6)  # raw h (0-1)
    obj_conf = torch.sigmoid(preds[..., 4])  # objectness

    # Softmax over class channels (per cell)
    class_logits = preds[..., 5:]  # (B, gh, gw, 3)
    class_prob = F.softmax(class_logits, dim=-1)  # (B, gh, gw, 3)
    class_id = class_prob.argmax(dim=-1)  # (B, gh, gw)
    class_conf = class_prob.max(dim=-1).values  # (B, gh, gw)

    # ------------------------------------------------------------------
    # 2. Grid offsets — broadcastable
    # ------------------------------------------------------------------
    gy = torch.arange(grid_h, device=device).float().view(1, grid_h, 1)
    gx = torch.arange(grid_w, device=device).float().view(1, 1, grid_w)

    # Expand to (B, gh, gw)
    gy = gy.expand(B, -1, grid_w)
    gx = gx.expand(B, grid_h, -1)

    # ------------------------------------------------------------------
    # 3. Center in image coordinates [0,1]
    # ------------------------------------------------------------------
    cx = (gx + x_rel) / grid_w  # (B, gh, gw)
    cy = (gy + y_rel) / grid_h

    # Ensure same shape for arithmetic
    half_w = w_pred / 2
    half_h = h_pred / 2

    # Clamp to image bounds
    xmin = (cx - half_w).clamp(0, 1)
    xmax = (cx + half_w).clamp(0, 1)
    ymin = (cy - half_h).clamp(0, 1)
    ymax = (cy + half_h).clamp(0, 1)

    # Final detection score
    score = obj_conf * class_conf

    # ------------------------------------------------------------------
    # 4. Stack all → (B, N, 7)
    # ------------------------------------------------------------------
    N = grid_h * grid_w
    boxes = torch.stack([
        xmin, ymin, xmax, ymax,
        score,
        class_id.float(),
        class_conf
    ], dim=-1)  # (B, gh, gw, 7)
    boxes = boxes.view(B, N, 7)  # (B, N, 7)

    # ------------------------------------------------------------------
    # 5. Filter + per-class NMS
    # ------------------------------------------------------------------
    results = []
    for b in range(B):
        det = boxes[b]
        keep = det[:, 4] > conf_thresh
        det = det[keep]

        if det.shape[0] == 0:
            results.append(torch.empty(0, 7, device=device))
            continue

        final = []
        for cls in range(num_classes):
            mask = det[:, 5] == cls
            if not mask.any():
                continue
            cand = det[mask]
            keep_idx = torchvision.ops.nms(
                cand[:, :4], cand[:, 4], nms_iou_thresh
            )
            final.append(cand[keep_idx])

        results.append(torch.cat(final, dim=0) if final else torch.empty(0, 7, device=device))

    return results

def t_decode_predictions() -> None:
    target1 = [[100, 200, 200, 300, 2]]
    target2 = [[0, 250, 200, 300, 0], [0, 100, 100, 300, 1]]
    result = collate_fn([
        {'image': torch.rand(3,512,512), 'bboxes': target1},
        {'image': torch.rand(3,512,512), 'bboxes': target2}
    ])
    target = result['target']

    # Add class probabilities AFTER channel 5
    prob = torch.zeros(2, 3, 16, 16)
    prob[0, 2, 7, 4] = 1.0
    prob[1, 0, 8, 3] = 1.0
    prob[1, 1, 6, 1] = 1.0
    target = torch.cat([target, prob], dim=1)  # (2,9,16,16)

    actual = decode_prediction(target)
    print('Actual:  ', actual)

    expected = [target1, [target2[1], target2[0]]]
    print('Expected:', expected)

    assert actual == expected
    print("TEST PASSED")


if __name__ == '__main__':

    t_decode_predictions()


