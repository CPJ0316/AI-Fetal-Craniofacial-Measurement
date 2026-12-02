import os
import json
import cv2
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import timm
from pathlib import Path
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from pathlib import Path

def letterbox(img, new_shape=(640, 640)):
    shape = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw = (new_shape[1] - new_unpad[0]) / 2
    dh = (new_shape[0] - new_unpad[1]) / 2
    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top,    bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left,   right  = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img, r, (dw, dh)


def get_max_preds(batch_heatmaps):
    batch_size, num_joints, h, w = batch_heatmaps.shape
    hm_flat = batch_heatmaps.reshape((batch_size, num_joints, -1))
    idx     = torch.argmax(hm_flat, 2).unsqueeze(-1)
    preds   = torch.cat([idx % w, idx // w], dim=2).float()
    return preds


def get_dark_preds(batch_heatmaps):
    """DARK：Distribution-Aware Coordinate Representation（亞像素修正）"""
    batch_size, num_joints, h, w = batch_heatmaps.shape
    hm_flat = batch_heatmaps.reshape((batch_size, num_joints, -1))
    idx     = torch.argmax(hm_flat, 2).unsqueeze(-1)
    preds   = torch.cat([idx % w, idx // w], dim=2).float()

    preds_np = preds.cpu().numpy()
    hm_np    = batch_heatmaps.cpu().numpy()

    for b in range(batch_size):
        for j in range(num_joints):
            px, py = int(preds_np[b, j, 0]), int(preds_np[b, j, 1])
            if 1 < px < w-1 and 1 < py < h-1:
                hm  = hm_np[b, j]
                l   = np.log(np.maximum(hm[py,   px],   1e-6))
                lx  = np.log(np.maximum(hm[py,   px+1], 1e-6))
                lnx = np.log(np.maximum(hm[py,   px-1], 1e-6))
                ly  = np.log(np.maximum(hm[py+1, px],   1e-6))
                lny = np.log(np.maximum(hm[py-1, px],   1e-6))
                dx  = 0.5  * (lx - lnx)
                dy  = 0.5  * (ly - lny)
                dxx = lx   - 2*l + lnx
                dyy = ly   - 2*l + lny
                dxy = 0.25 * (np.log(np.maximum(hm[py+1, px+1], 1e-6))
                            - np.log(np.maximum(hm[py+1, px-1], 1e-6))
                            - np.log(np.maximum(hm[py-1, px+1], 1e-6))
                            + np.log(np.maximum(hm[py-1, px-1], 1e-6)))
                hessian    = np.array([[dxx, dxy], [dxy, dyy]])
                derivative = np.array([dx, dy])
                if np.linalg.det(hessian) != 0:
                    offset = -np.linalg.inv(hessian) @ derivative
                    if np.all(np.abs(offset) <= 0.5):
                        preds_np[b, j] += offset

    return torch.from_numpy(preds_np).to(batch_heatmaps.device)


class SimplePoseModel(nn.Module):
    def __init__(self, model_type, ratio, num_keypoints=8, img_size=640):
        super().__init__()
        self.ratio = ratio
        if model_type == 'hrnet':
            self.backbone = timm.create_model('hrnet_w32', pretrained=True, features_only=True)
            ch = self.backbone.feature_info.channels()[0]
            self.head = nn.Conv2d(ch, num_keypoints, 1)
        elif model_type == 'vitpose':
            self.backbone = timm.create_model(
                'vit_small_patch16_224', pretrained=True,
                num_classes=0, global_pool='', img_size=img_size
            )
            self.head = nn.Sequential(
                nn.ConvTranspose2d(384, 128, 4, 2, 1),
                nn.ReLU(),
                nn.ConvTranspose2d(128, num_keypoints, 4, 2, 1)

            )
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    def forward(self, x):
        feat = self.backbone(x)
        if isinstance(feat, list):
            out = self.head(feat[0])
        else:
            B, N, C = feat.shape
            if int(N**0.5)**2 != N:
                feat = feat[:, 1:, :]
                N    = N - 1
            H = W = int(N**0.5)
            out = self.head(feat.transpose(1, 2).reshape(B, C, H, W))
        #target_h, target_w = x.shape[2] // self.ratio, x.shape[3] // self.ratio
        target_h = int(x.shape[2] // self.ratio)
        target_w = int(x.shape[3] // self.ratio)
       
        if out.shape[2] != target_h or out.shape[3] != target_w:
            out = torch.nn.functional.interpolate(
                out, size=(target_h, target_w), mode='bilinear', align_corners=False)
        return out

'''
class FetalTimmModelWrapper_letterbox:
    """推論介面（letterbox 前處理，對應 ver0 無 Normalize 訓練）"""
    def __init__(self, model_type, ratio, checkpoint_path, imgsz=640, device='cuda'):
        self.device = torch.device(device)
        self.imgsz  = imgsz
        self.ratio = ratio
        self.model  = SimplePoseModel(model_type, num_keypoints=8, img_size=imgsz).to(self.device)
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
        self.model.eval()
        print(f"{model_type.upper()} 權重載入：{checkpoint_path}")

    @torch.no_grad()
    def predict(self, img_bgr):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_input, r, (dw, dh) = letterbox(img_rgb, (self.imgsz, self.imgsz))
        tensor = torch.from_numpy(img_input).permute(2, 0, 1).float().to(self.device) / 255.0
        tensor = tensor.unsqueeze(0)
        hm     = self.model(tensor)
        def rescale(pts):
            pts_np = pts.cpu().numpy()[0]
            #return (pts_np * 4.0 - np.array([dw, dh])) / r
            return (pts_np * self.ratio - np.array([dw, dh])) / r
        return {'orig': rescale(get_max_preds(hm)), 'dark': rescale(get_dark_preds(hm))}
'''
class FetalTimmModelWrapper_albumentations:
    """推論介面（albumentations 前處理，對應 ver1~ver5 訓練，完美對齊舊版草稿檔 (1)）"""
    def __init__(self, model_type,ratio, checkpoint_path, imgsz=640, device='cuda'):
        self.device = torch.device(device)
        self.imgsz  = imgsz
        self.ratio = ratio
        self.model  = SimplePoseModel(model_type, ratio, num_keypoints=8, img_size=imgsz).to(self.device)
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
        self.model.eval()
        self.val_transform = A.Compose([
            A.LongestMaxSize(max_size=imgsz),
            A.PadIfNeeded(min_height=imgsz, min_width=imgsz, border_mode=cv2.BORDER_REPLICATE),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))
        print(f"✅ {model_type.upper()} 權重載入成功：{checkpoint_path}")

    @torch.no_grad()
    def predict(self, img_bgr):
        orig_h, orig_w = img_bgr.shape[:2]
        img_rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # 透過虛擬點瞞過 Albumentations 取得精確前處理
        aug      = self.val_transform(image=img_rgb, keypoints=[[0.0, 0.0]])
        tensor   = aug['image'].to(self.device).unsqueeze(0)
        hm       = self.model(tensor)

        # 完美還原舊版草稿檔 (1) 的縮放比例與 dw/dh 計算邏輯
        r        = min(self.imgsz / orig_h, self.imgsz / orig_w)
        new_unpad_w = int(round(orig_w * r))
        new_unpad_h = int(round(orig_h * r))
        dw       = (self.imgsz - new_unpad_w) / 2.0
        dh       = (self.imgsz - new_unpad_h) / 2.0

        def rescale_coords_albumentations(pts):
            pts_np = pts.cpu().numpy()[0]
            # Heatmap 座標乘以 4 放大回 640 尺度空間
            coords_640 = pts_np * self.ratio
            # 逆推：(640座標 - 補邊偏移量) / 縮放比例
            coords_orig_scale = np.zeros_like(coords_640)
            coords_orig_scale[:, 0] = (coords_640[:, 0] - dw) / r
            coords_orig_scale[:, 1] = (coords_640[:, 1] - dh) / r
            return coords_orig_scale

        return {
            'orig': rescale_coords_albumentations(get_max_preds(hm)), 
            'dark': rescale_coords_albumentations(get_dark_preds(hm))
        }
    
class FetalTimmModelWrapper_albumentations_TTA:
    """進階 TTA 多尺度評估介面（修復 ViT 位置編碼不匹配問題，支援 320x320 大圖與亞像素 DARK）"""
    def __init__(self, model_type, ratio, checkpoint_path, gray, imgsz=640, device='cuda'):
        self.device = torch.device(device)
        self.base_imgsz = imgsz
        self.model_type = model_type
        self.ratio = ratio
        self.gray = gray
        self.model = SimplePoseModel(model_type, ratio, num_keypoints=8, img_size=imgsz).to(self.device)
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
        self.model.eval()
        
        # 解鎖 ViT Backbone 對動態輸入尺寸的硬性限制
        if model_type == 'vitpose':
            if hasattr(self.model.backbone, 'patch_embed'):
                self.model.backbone.patch_embed.strict_img_size = False
            
            # 🌟 核心防禦：備份原始 640x640 下的高質量位置編碼，避免後續重複縮放失真
            if hasattr(self.model.backbone, 'pos_embed'):
                self.orig_pos_embed = self.model.backbone.pos_embed.clone().detach()
                print("💾 已成功備份 ViT 原生位置編碼（Positional Embedding）。")
            print("🔓 已成功關閉 ViT 嚴格尺寸檢查，開通動態多尺度測試通道。")
            
        print(f"🚀 [TTA 介面啟動] {model_type.upper()} 權重載入，準備進行多尺度測試...")

    @torch.no_grad()
    def predict(self, img_bgr):
        orig_h, orig_w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # 定義要測試的多尺度清單
        test_scales = [512, 640, 768]
        
        all_orig_preds = []
        all_dark_preds = []
        
        for scale in test_scales:
            # 🌟🌟🌟 核心安全修正：動態插值位置編碼以完美適配當前 Scale 尺度
            if self.model_type == 'vitpose' and hasattr(self.model.backbone, 'pos_embed'):
                channels = self.orig_pos_embed.shape[2]
                orig_grid_h = orig_grid_w = 40  # 640/16 = 40
                num_extra_tokens = self.orig_pos_embed.shape[1] - (orig_grid_h * orig_grid_w)
                
                # 1. 拆分 CLS token 與空間網格編碼
                cls_token_embed = self.orig_pos_embed[:, :num_extra_tokens, :]
                src_grid_embed = self.orig_pos_embed[:, num_extra_tokens:, :]
                
                # 2. 轉成 2D 圖片矩陣格式以進行幾何插值 (1, channels, 40, 40)
                src_grid_embed = src_grid_embed.reshape(1, orig_grid_h, orig_grid_w, channels).permute(0, 3, 1, 2)
                
                # 3. 計算目標網格大小 (512//16=32, 640//16=40, 768//16=48)
                tgt_grid_h = tgt_grid_w = scale // 16
                
                # 4. 執行雙三次插值平滑縮放 (學術界標準作法)
                tgt_grid_embed = torch.nn.functional.interpolate(
                    src_grid_embed, 
                    size=(tgt_grid_h, tgt_grid_w), 
                    mode='bicubic', 
                    align_corners=False
                )
                
                # 5. 轉回 1D 序列格式並重新與 CLS Token 拼接
                tgt_grid_embed = tgt_grid_embed.permute(0, 2, 3, 1).reshape(1, tgt_grid_h * tgt_grid_w, channels)
                new_pos_embed = torch.cat([cls_token_embed, tgt_grid_embed], dim=1)
                
                # 6. 強行覆蓋骨幹網路的 Parameters 讓 forward 讀取最新尺度
                self.model.backbone.pos_embed = torch.nn.Parameter(new_pos_embed)

            # ── 以下前處理、推論與還原邏輯維持完美不變 ──
            if(self.gray):
                scale_transform = A.Compose([
                A.LongestMaxSize(max_size=scale),
                A.PadIfNeeded(min_height=scale, min_width=scale, border_mode=cv2.BORDER_CONSTANT, fill=[128, 128, 128]),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
                ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))
               
            else:   
                scale_transform = A.Compose([
                    A.LongestMaxSize(max_size=scale),
                    A.PadIfNeeded(min_height=scale, min_width=scale, border_mode=cv2.BORDER_REPLICATE),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2()
                ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))
            
            aug = scale_transform(image=img_rgb, keypoints=[[0.0, 0.0]])
            tensor = aug['image'].to(self.device).unsqueeze(0)
            hm = self.model(tensor) 

            preds_orig = get_max_preds(hm)
            preds_dark = get_dark_preds(hm)
            
            r = min(scale / orig_h, scale / orig_w)
            new_unpad_w = int(round(orig_w * r))
            new_unpad_h = int(round(orig_h * r))
            dw = (scale - new_unpad_w) / 2.0
            dh = (scale - new_unpad_h) / 2.0
            
            def rescale_to_absolute_orig(pts):
                pts_np = pts.cpu().numpy()[0]
                coords_scale = pts_np * self.ratio  # 對齊大圖 320x320 
                
                coords_absolute = np.zeros_like(coords_scale)
                coords_absolute[:, 0] = (coords_scale[:, 0] - dw) / r
                coords_absolute[:, 1] = (coords_scale[:, 1] - dh) / r
                return coords_absolute

            all_orig_preds.append(rescale_to_absolute_orig(preds_orig))
            all_dark_preds.append(rescale_to_absolute_orig(preds_dark))
            
        final_orig_coords = np.mean(all_orig_preds, axis=0)
        final_dark_coords = np.mean(all_dark_preds, axis=0)
        
        return {
            'orig': final_orig_coords, 
            'dark': final_dark_coords
        }
    
