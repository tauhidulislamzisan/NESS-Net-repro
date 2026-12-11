import os
import cv2
import numpy as np

# [repro] removed hard-coded CUDA_VISIBLE_DEVICES; set it in the shell if needed

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # [repro] CPU fallback


class _NoGPUWrap(nn.Module):
    """[repro] Stand-in for DataParallel when no GPU is visible; keeps the same 'module.' key prefix."""
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def wrap_parallel(model, gpu_ids=None):
    """[repro] DataParallel over every visible GPU; CPU-only smoke tests get a wrapper with the same keys."""
    gpu_ids = list(range(torch.cuda.device_count())) if gpu_ids is None else gpu_ids
    return nn.DataParallel(model, device_ids=gpu_ids) if gpu_ids else _NoGPUWrap(model)

fx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).astype(np.float32)
fy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).astype(np.float32)
fx = np.reshape(fx, (1, 1, 3, 3))
fy = np.reshape(fy, (1, 1, 3, 3))
fx = Variable(torch.from_numpy(fx)).to(device)
fy = Variable(torch.from_numpy(fy)).to(device)
contour_th = 1.5


SEED = 42
torch.manual_seed(SEED)   
torch.cuda.manual_seed(SEED)          
torch.cuda.manual_seed_all(SEED)      
torch.backends.cudnn.deterministic = True  
torch.backends.cudnn.benchmark = False     

def label_edge_prediction(label):                         
    # convert label to edge
    label = label.gt(0.5).float()
    label = F.pad(label, (1, 1, 1, 1), mode='replicate')
    label_fx = F.conv2d(label, fx)
    label_fy = F.conv2d(label, fy)
    label_grad = torch.sqrt(torch.mul(label_fx, label_fx) + torch.mul(label_fy, label_fy))
    label_grad = torch.gt(label_grad, contour_th).float()
    return label_grad


def pred_edge_prediction(pred):
    # infer edge from prediction
    pred = F.pad(pred, (1, 1, 1, 1), mode='replicate')
    pred_fx = F.conv2d(pred, fx)
    pred_fy = F.conv2d(pred, fy)
    pred_grad = (pred_fx*pred_fx + pred_fy*pred_fy).sqrt().tanh()
    return pred_grad


def clip_gradient(optimizer, grad_clip):
    for group in optimizer.param_groups:
        for param in group['params']:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


def adjust_lr(optimizer, init_lr, epoch, decay_rate=0.1, decay_epoch=30):
    decay = decay_rate ** (epoch // decay_epoch)
    for param_group in optimizer.param_groups:
        param_group['lr'] *= decay


def visualize_prediction(pred, type, vis_dir):
    for i in range(pred.shape[0]):
        pred_vis = pred[i, :, :, :]
        pred_vis = pred_vis.detach().cpu().numpy().squeeze()
        pred_vis = (pred_vis - pred_vis.min()) / (pred_vis.max() - pred_vis.min() + 1e-8)
        pred_vis *= 255.0
        pred_vis = pred_vis.astype(np.uint8)
        cv2.imwrite(os.path.join(vis_dir, '{:02d}_{}.png'.format(i, type)), pred_vis)

