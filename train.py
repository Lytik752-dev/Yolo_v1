import os
import torch
import torch.nn as nn
import random
import yaml
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from tqdm import tqdm
from detector import YOLOV1
from dataset import PascalDataset, collate_fn
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2
from torch.optim.lr_scheduler import MultiStepLR
from yolo_loss import YOLOV1Loss
from utils import draw_grid, draw_cls_grid, draw_cls_text, visualize

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(21)

mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)

config_path = "config/yolo.yaml"
with open(config_path, 'r') as file:
    config = yaml.safe_load(file)

train_transform = A.Compose(
    [
        A.Resize(512, 512),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ],
    # Вот тут мы говорим что хотим pascal_voc
    bbox_params=dict(format="pascal_voc", min_visibility=0.3),
)

test_transform = A.Compose(
    [
        A.Resize(512, 512),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ],
    bbox_params=dict(format="pascal_voc", min_visibility=0.5),
)
train_ds = PascalDataset(root="./data/", transform=train_transform, train=True)
test_ds = PascalDataset(root="./data/", transform=test_transform, train=False)

train_loader = torch.utils.data.DataLoader(train_ds,
                                           batch_size=16,

                                           collate_fn=lambda x: collate_fn(x, downsample=32, B=2, C=3),
                                           shuffle=True
                                           )
test_loader = torch.utils.data.DataLoader(test_ds,
                                          batch_size=16,
                                          collate_fn=lambda x: collate_fn(x, downsample=32, B=2, C=3),
                                          shuffle=False
                                          )

dataset_config = config['dataset_params']
model_config = config['model_params']
train_config = config['train_params']

seed = train_config['seed']
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

def train():
    yolo_model = YOLOV1(im_size=dataset_config['im_size'],
                        num_classes=dataset_config['num_classes'],
                        model_config=model_config)
    yolo_model.train()
    yolo_model.to(device)
    if os.path.exists(os.path.join(train_config['task_name'],
                                   train_config['ckpt_name'])):
        print('Loading checkpoint as one exists')
        yolo_model.load_state_dict(torch.load(
            os.path.join(train_config['task_name'],
                         train_config['ckpt_name']),
            map_location=device))
    if not os.path.exists(train_config['task_name']):
        os.mkdir(train_config['task_name'])

    optimizer = torch.optim.SGD(lr=train_config['lr'],
                                params=filter(lambda p: p.requires_grad,
                                              yolo_model.parameters()),
                                weight_decay=5E-4,
                                momentum=0.9)

    scheduler = MultiStepLR(optimizer, milestones=train_config['lr_steps'], gamma=0.5)
    criterion = YOLOV1Loss(C=dataset_config['num_classes'], S=model_config["S"], B=model_config["B"])
    acc_steps = train_config['acc_steps']
    num_epochs = train_config['num_epochs']
    steps = 0
    for epoch_idx in range(num_epochs):
        losses = []
        optimizer.zero_grad()
        for idx, batch in enumerate(tqdm(train_loader)):
            ims = batch["image"].to(device)
            yolo_targets = batch["target"].to(device)

            im = torch.cat([im.unsqueeze(0).float().to(device) for im in ims], dim=0)
            yolo_preds = yolo_model(im)
            loss = criterion(yolo_preds, yolo_targets, use_sigmoid=model_config['use_sigmoid'])
            loss = loss / acc_steps
            loss.backward()
            losses.append(loss.item())
            if (idx + 1) % acc_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
            if steps % train_config['log_steps'] == 0:
                print('Loss : {:.4f}'.format(np.mean(losses)))
            if torch.isnan(loss):
                print('Loss is becoming nan. Exiting')
                exit(0)
            steps += 1
        print('Finished epoch {}'.format(epoch_idx + 1))
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
        torch.save(yolo_model.state_dict(), os.path.join(train_config['task_name'],
                                                         train_config['ckpt_name']))
    print('Done Training...')
    return yolo_model


def infer(yolo_model, voc_dataset, test_loader, config):
    if not os.path.exists('samples'):
        os.mkdir('samples')

    conf_threshold = config['train_params']['infer_conf_threshold']
    nms_threshold = config['train_params']['nms_threshold']

    num_samples = 5

    for i in tqdm(range(num_samples)):
        batch = next(iter(test_loader))

        im_tensor = batch['image']
        fnames = batch['fname']

        out = yolo_model(im_tensor.to(device))
        for o, fname in zip(out, fnames):
            boxes, scores, labels = convert_yolo_pred_x1y1x2y2(o,
                                                               S=yolo_model.S,
                                                               B=yolo_model.B,
                                                               C=yolo_model.C,
                                                               use_sigmoid=config['model_params']['use_sigmoid'])

            # Confidence Score Thresholding
            keep = torch.where(scores > conf_threshold)[0]
            boxes = boxes[keep]
            scores = scores[keep]
            labels = labels[keep]

            # NMS
            keep_mask = torch.zeros_like(scores, dtype=torch.bool)
            for class_id in torch.unique(labels):
                curr_indices = torch.where(labels == class_id)[0]
                curr_keep_indices = torch.ops.torchvision.nms(boxes[curr_indices],
                                                              scores[curr_indices],
                                                              nms_threshold)
                keep_mask[curr_indices[curr_keep_indices]] = True
            keep = torch.where(keep_mask)[0]
            boxes = boxes[keep]
            scores = scores[keep]
            labels = labels[keep]

            #################
            # Visualization #
            #################

            if not os.path.exists('samples/preds'):
                os.mkdir('samples/preds')
            if not os.path.exists('samples/grid_cls'):
                os.mkdir('samples/grid_cls')

            im = cv2.imread(fname)
            h, w = im.shape[:2]
            # Scale prediction boxes x1y1x2y2 from 0-1 to 0-w and 0-h
            boxes[..., 0::2] = (w * boxes[..., 0::2])
            boxes[..., 1::2] = (h * boxes[..., 1::2])

            out_img = visualize(image=im,
                                bboxes=boxes.detach().cpu().numpy(),
                                category_ids=labels.detach().cpu().numpy(),
                                category_id_to_name=voc_dataset.class_dict_inv,
                                scores=scores.detach().cpu().numpy())
            img_name = os.path.basename(fname)

            cv2.imwrite(f'samples/preds/{img_name}', out_img)

            # Below lines of code are only for drawing class prob map
            im = cv2.resize(im, (yolo_model.im_size, yolo_model.im_size))

            # Draw a SxS grid on image
            grid_im = draw_grid(im, (yolo_model.S, yolo_model.S))

            o = o.reshape((yolo_model.S, yolo_model.S, 5 * yolo_model.B + yolo_model.C))
            cls_val, cls_idx = torch.max(o[..., 5 * yolo_model.B:], dim=-1)

            # Draw colored squares for probability mappings on image
            rect_im = draw_cls_grid(im, cls_idx, (yolo_model.S, yolo_model.S))
            # Draw grid again on top of this image
            rect_im = draw_grid(rect_im, (yolo_model.S, yolo_model.S))

            # Overlay image with grid and cls mappings with grid on top of each other
            res = cv2.addWeighted(rect_im, 0.5, grid_im, 0.5, 1.0)
            # Write class labels on grid on this image
            res = draw_cls_text(res, cls_idx, voc_dataset.class_dict_inv, (yolo_model.S, yolo_model.S))
            cv2.imwrite(f'samples/grid_cls/{img_name}_grid_map.jpeg', res)
    print('Done Detecting...')

def convert_yolo_pred_x1y1x2y2(yolo_pred, S, B, C, use_sigmoid=False):
    r"""
    Method converts yolo predictions to
    x1y1x2y2 format
    """
    out = yolo_pred.reshape((S, S, 5 * B + C))
    out = out.clone()
    if use_sigmoid:
        box_part = out[..., :5 * B]
        out[..., :5 * B] = torch.sigmoid(box_part)
    out = torch.clamp(out, min=0., max=1.)
    class_score, class_idx = torch.max(out[..., 5 * B:], dim=-1)

    # Create a grid using these shifts
    # Will use these for converting x_center_offset/y_center_offset
    # values to x1/y1/x2/y2(normalized 0-1)
    # S cells = 1 => each cell adds 1/S pixels of shift
    shifts_x = torch.arange(0, S, dtype=torch.int32, device=out.device) * 1 / float(S)
    shifts_y = torch.arange(0, S, dtype=torch.int32, device=out.device) * 1 / float(S)
    shifts_y, shifts_x = torch.meshgrid(shifts_y, shifts_x, indexing="ij")

    boxes = []
    confidences = []
    labels = []
    for box_idx in range(B):
        # xc_offset yc_offset w h -> x1 y1 x2 y2
        boxes_x1 = ((out[..., box_idx * 5] * 1 / float(S) + shifts_x) -
                    0.5 * torch.square(out[..., 2 + box_idx * 5])).reshape(-1, 1)
        boxes_y1 = ((out[..., 1 + box_idx * 5] * 1 / float(S) + shifts_y) -
                    0.5 * torch.square(out[..., 3 + box_idx * 5])).reshape(-1, 1)
        boxes_x2 = ((out[..., box_idx * 5] * 1 / float(S) + shifts_x) +
                    0.5 * torch.square(out[..., 2 + box_idx * 5])).reshape(-1, 1)
        boxes_y2 = ((out[..., box_idx * 5] * 1 / float(S) + shifts_y) +
                    0.5 * torch.square(out[..., 3 + box_idx * 5])).reshape(-1, 1)
        boxes.append(torch.cat([boxes_x1, boxes_y1, boxes_x2, boxes_y2], dim=-1))
        confidences.append((out[..., 4 + box_idx * 5] * class_score).reshape(-1))
        labels.append(class_idx.reshape(-1))
    boxes = torch.cat(boxes, dim=0)
    scores = torch.cat(confidences, dim=0)
    labels = torch.cat(labels, dim=0)
    return boxes, scores, labels


if __name__ == '__main__':
    yolo_model = YOLOV1(im_size=dataset_config['im_size'],
                        num_classes=dataset_config['num_classes'],
                        model_config=model_config)
    yolo_model.eval().to(device)
    yolo_model.load_state_dict(torch.load('voc/yolo_voc2007.pth'))
    yolo_model = train()
    infer(yolo_model= yolo_model, voc_dataset=test_ds, test_loader=test_loader, config=config)