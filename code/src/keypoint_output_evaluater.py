import os
import gc
import json
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import joblib

# =========================================================================
# 🏛️ 1. 父類別：幾何與醫學指標核心中樞 (唯有數學公式，不負責推論)
# =========================================================================
class FetalGeometryBase:
    def __init__(self, pck_threshold=0.05, angle_threshold=10, conf_threshold=0.01):
        self.kpt_names = ['forehead_1', 'forehead_2', 'nasion', 'palate_1', 
                          'palate_2', 'upper_lip', 'mandible', 'mentum_tip']
        self.cli_names = ['FMF', 'FMA', 'IFA', 'PL_Dist']
        self.normal_range=['78.8~87.0','68.01~78.03','74.75~82.89','None']
        self.pck_threshold = pck_threshold
        self.angle_threshold = angle_threshold
        self.conf_threshold = conf_threshold
        self.color_gt = (0, 165, 255)   # 橘紅 (GT)
        self.color_pd = (255, 200, 0)   # 亮藍 (Pred)
        self.best_params = {
            'use_adsharpen': True,  
            'ads_n_iter': 15,
            'ads_kappa': 40.0,
            'ads_strength': 1.0,
            'use_clahe': True,
            'clahe_clip': 2.5,
            'clahe_tile': 12
        }

    def _get_line_intersection(self, p1, p2, p3, p4):
        """輸入四個點 (p1, p2 連線和 p3, p4 連線)，回傳無限延伸後的交點座標"""
        # 利用行列式解線性方程組 (Cramer's Rule)
        xdiff = np.array([p1[0] - p2[0], p3[0] - p4[0]])
        ydiff = np.array([p1[1] - p2[1], p3[1] - p4[1]])

        def det(v1, v2): return v1[0] * v2[1] - v1[1] * v2[0]

        div = det(xdiff, ydiff)
        if abs(div) < 1e-9: 
            return None # 兩直線平行，無交點

        d = np.array([det(p1, p2), det(p3, p4)])
        x = det(d, xdiff) / div
        y = det(d, ydiff) / div
        return np.array([x, y], dtype=np.float32)
    def _get_clinical_indicators(self, coords, vis_mask):
        res = {}
        
        # ── 基礎向量夾角計算（純量，0~180度） ──
        def angle_pure(v1, v2):
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 * n2 < 1e-9: return np.nan
            return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))

        # 點位語意宣告 (對照 KPT_ORDER 索引)
        # 0: forehead_1, 1: forehead_2, 2: nasion, 3: palate_1, 4: palate_2
        # 5: upper_lip, 6: mandible, 7: mentum_tip
        
        # 共用面部 Profile 線向量 (upper_lip -> mentum_tip)
        v_profile = None
        if all(vis_mask[[5, 7]] > 0):
            v_profile = coords[7] - coords[5]

        # ── 1. FMF 計算 (修正：改用交點向量法，與 FMA/IFA 策略統一) ──
        if all(vis_mask[[0, 1, 3, 4]] > 0):
            p0, p1 = coords[0], coords[1]  # forehead_1, forehead_2
            p3, p4 = coords[3], coords[4]  # palate_1, palate_2

            # 找到額骨線與腭骨線的實體交點
            p_cross_fmf = self._get_line_intersection(p0, p1, p3, p4)

            if p_cross_fmf is not None:
                # 最遠端點法：從交點看，選距離較遠的端點
                v_cross_to_fore = (
                    p1 - p_cross_fmf if np.linalg.norm(p1 - p_cross_fmf) > np.linalg.norm(p0 - p_cross_fmf)
                    else p0 - p_cross_fmf
                )
                v_cross_to_palate = (
                    p4 - p_cross_fmf if np.linalg.norm(p4 - p_cross_fmf) > np.linalg.norm(p3 - p_cross_fmf)
                    else p3 - p_cross_fmf
                )

                res['FMF'] = angle_pure(v_cross_to_fore, v_cross_to_palate)
            else:
                res['FMF'] = np.nan
        else:
            res['FMF'] = np.nan

        # ── 2. FMA 計算 (統一策略：採用「最遠端點法」，確保向量朝解剖外側延伸) ──
        if all(vis_mask[[3, 4, 5, 7]] > 0) and v_profile is not None:
            p3, p4 = coords[3], coords[4] # palate_1, palate_2
            p5, p7 = coords[5], coords[7] # upper_lip, mentum_tip
            
            # 尋找硬腭線與面部 Profile 線的實體交點
            p_cross_fma = self._get_line_intersection(p3, p4, p5, p7)
            
            if p_cross_fma is not None:
                # 🎯 最遠端點法：從交點看，選擇距離較遠的端點作為向量終點，強迫向量向外發射
                v_cross_to_palate = (
                    p4 - p_cross_fma if np.linalg.norm(p4 - p_cross_fma) > np.linalg.norm(p3 - p_cross_fma)
                    else p3 - p_cross_fma
                )
                v_cross_to_face = (
                    p7 - p_cross_fma if np.linalg.norm(p7 - p_cross_fma) > np.linalg.norm(p5 - p_cross_fma)
                    else p5 - p_cross_fma
                )
                
                res['FMA'] = angle_pure(v_cross_to_palate, v_cross_to_face)
            else:
                res['FMA'] = np.nan
        else:
            res['FMA'] = np.nan

        # ── 3. IFA 計算 (統一策略：完美修正情況 A、B、C 漏洞，同步引入最遠端點法) ──
        if all(vis_mask[[0, 1, 2, 5, 7]] > 0) and v_profile is not None:
            p0, p1, p2 = coords[0], coords[1], coords[2] # forehead_1, forehead_2, nasion
            p5, p7 = coords[5], coords[7]               # upper_lip, mentum_tip
            
            # 步驟 A：計算額骨線基準向量
            v_fore_line = p1 - p0 
            
            # 步驟 B：建立垂直於額骨線的基礎法線
            v_norm_dir = np.array([-v_fore_line[1], v_fore_line[0]], dtype=np.float32)
            
            # 讓法線朝向面部輪廓大方向（參考 Nasion 到 Mentum_tip 的相對解剖方位指南針）
            v_face_dir = p7 - p2
            if np.dot(v_norm_dir, v_face_dir) < 0:
                v_norm_dir = -v_norm_dir
                
            # 步驟 C：求「Nasion 法線」與「真實面部 Profile 線 (p5-p7)」的實體交叉點
            p_norm_virtual = p2 + v_norm_dir
            p_cross_ifa = self._get_line_intersection(p2, p_norm_virtual, p5, p7)
            
            if p_cross_ifa is not None:
                # 步驟 D：從實體交點發射向量
                v_cross_to_nasion = p2 - p_cross_ifa     # Nasion 是法線固定解剖錨點，維持不變
                
                # 🎯 完美定稿：與 FMA 一致，面部側改用「最遠端點法」進行動態端點選擇
                v_cross_to_lip = (
                    p5 - p_cross_ifa if np.linalg.norm(p5 - p_cross_ifa) > np.linalg.norm(p7 - p_cross_ifa)
                    else p7 - p_cross_ifa
                )
                
                res['IFA'] = angle_pure(v_cross_to_nasion, v_cross_to_lip)
            else:
                res['IFA'] = np.nan
        else:
            res['IFA'] = np.nan

        # ── 4. PL_Dist 計算 (維持標準二維外積面積法) ──────────────────
        if all(vis_mask[[0, 2, 6]] > 0):
            p0, p2, p6 = coords[0], coords[2], coords[6]   # forehead_1, nasion, mandible
            v_line = p6 - p2   # Nasion -> Mandible
            v_point = p0 - p2  # Nasion -> Forehead_1
            
            line_len = np.linalg.norm(v_line)
            if line_len > 1e-9:
                area = abs(v_point[0] * v_line[1] - v_point[1] * v_line[0])
                res['PL_Dist'] = float(area / line_len)
            else:
                res['PL_Dist'] = np.nan
        else:
            res['PL_Dist'] = np.nan
            
        return res

    def _draw_clinical_geometry(self, img, coords, vis_mask, color, thickness=1, extend=True,answer=True):
        h, w = img.shape[:2]
        canvas_h = 80
        def to_pt(pt): return (int(round(pt[0])), int(round(pt[1])))

        def draw_line(idx1, idx2, should_extend=True):
            if all(vis_mask[[idx1, idx2]] > 0):
                p1, p2 = coords[idx1], coords[idx2]
                if should_extend:
                    direction = p2 - p1
                    norm = np.linalg.norm(direction)
                    if norm > 1e-6:
                        ext_p1 = p1 - (direction / norm) * 2000
                        ext_p2 = p2 + (direction / norm) * 2000
                        cv2.line(img, to_pt(ext_p1), to_pt(ext_p2), color, thickness, cv2.LINE_AA)
                else:
                    cv2.line(img, to_pt(p1), to_pt(p2), color, thickness, cv2.LINE_AA)

        draw_line(0, 1)  # forehead
        draw_line(3, 4)  # palate
        draw_line(5, 7)  # face (這條線會與下方的 Nasion 法線完美交叉！)
        draw_line(2, 6)  # PL line

        # 🌟 核心修正：實打實地繪製一條「通過 Nasion 且垂直於額骨線(0,1)」的延伸直線！
        if all(vis_mask[[0, 1, 2]] > 0):
            p_nasion = coords[2] # 🎯 鎖定 Nasion (點位 2) 作為幾何發射中心！
            v_fore = coords[1] - coords[0]
            # 計算額骨垂直法向量
            v_norm = np.array([-v_fore[1], v_fore[0]])
            v_norm_len = np.linalg.norm(v_norm)
            if v_norm_len > 1e-6:
                # 從 Nasion 出發，前後雙向噴射 2000 像素，形成完美的垂直穿透線
                ext_p_norm1 = p_nasion - (v_norm / v_norm_len) * 2000
                ext_p_norm2 = p_nasion + (v_norm / v_norm_len) * 2000
                # 畫出這條具有實質臨床意義的 IFA 基準法線
                cv2.line(img, to_pt(ext_p_norm1), to_pt(ext_p_norm2), color, thickness, cv2.LINE_AA)

        # PL_Dist 垂直投影線
        if all(vis_mask[[0, 2, 6]] > 0):
            p0, p2, p6 = coords[0], coords[2], coords[6]
            v26 = p6 - p2
            v26_sq = np.dot(v26, v26)
            if v26_sq > 1e-9:
                proj_pt = p2 + (np.dot(p0 - p2, v26) / v26_sq) * v26
                cv2.line(img, to_pt(p0), to_pt(proj_pt), color, 1, cv2.LINE_AA)

    def _append_stats_rows(self, df):
        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.empty: return df
        stats_df = pd.DataFrame(
            [numeric_df.mean(), numeric_df.std()],
            index=['AVERAGE', 'STD']
        )
        return pd.concat([df, stats_df])

    def _build_coco_cache(self, json_path):
        if hasattr(self, '_coco_cache_path') and self._coco_cache_path == str(json_path):
            return
        with open(json_path, 'r') as f:
            data = json.load(f)
        img_id_map = {x['id']: x['file_name'] for x in data['images']}
        ann_map = {}
        for ann in data['annotations']:
            fname = img_id_map.get(ann['image_id'], '')
            ann_map[fname] = ann
        self._coco_cache = ann_map
        self._coco_cache_path = str(json_path)

    def _load_label(self, path, w, h):
        gt_px = np.zeros((8, 2))
        path = Path(path)

        if path.is_file() and path.suffix.lower() == '.json':
            # COCO 大 JSON 模式（由外部傳入的是資料夾路徑，這裡接收 label_path_obj）
            # 此分支已在 evaluate_folder 中處理，不應直接進入
            pass

        if path.suffix == '.txt':
            with open(path, 'r') as f:
                l = f.readline().split()
                if len(l) > 5:
                    kpts = list(map(float, l[5:]))
                    for i in range(8):
                        gt_px[i] = [kpts[i*3]*w, kpts[i*3+1]*h]
                    gt_vis = np.array([kpts[i*3+2] for i in range(8)])
            d_norm = np.sqrt(w**2 + h**2)  
        else:
            with open(path, 'r') as f:
                data = json.load(f)
            lbl_map = {s['label']: s['points'][0] for s in data['shapes']}
            gt_px = np.array([lbl_map.get(n, [0, 0]) for n in self.kpt_names], dtype=np.float32)
            gt_vis = np.array([1.0 if n in lbl_map else 0.0 for n in self.kpt_names])
            d_norm =np.sqrt(w**2 + h**2)

        return gt_px, gt_vis, d_norm

    def get_advanced_metrics(self, df_pt_raw, df_cl_raw):
        total_imgs = df_cl_raw['Image'].nunique()
        thresholds = np.linspace(0.01, 0.15, 15)

        pck_orig_list, pck_dark_list = [], []
        gt_point_count = df_pt_raw['gt_exists'].sum()

        for t in thresholds:
            s_orig = df_pt_raw['dist'].notna() & (df_pt_raw['dist'] < df_pt_raw['d_norm'] * t)
            s_dark = df_pt_raw['dist_dark'].notna() & (df_pt_raw['dist_dark'] < df_pt_raw['d_norm'] * t)
            pck_orig_list.append(s_orig.sum() / gt_point_count * 100 if gt_point_count > 0 else 0)
            pck_dark_list.append(s_dark.sum() / gt_point_count * 100 if gt_point_count > 0 else 0)

        auc_orig = np.trapezoid(pck_orig_list, thresholds) / (thresholds[-1] - thresholds[0])
        auc_dark = np.trapezoid(pck_dark_list, thresholds) / (thresholds[-1] - thresholds[0])

        point_auc_dark_map = {}
        for name in self.kpt_names:
            sub = df_pt_raw[df_pt_raw['Point'] == name]
            pt_gt = sub['gt_exists'].sum()
            pt_pck = []
            for t in thresholds:
                s = (sub['status'] == 'TP') & (sub['dist_dark'] < sub['d_norm'] * t)
                pt_pck.append(s.sum() / pt_gt * 100 if pt_gt > 0 else 0)
            point_auc_dark_map[name] = np.trapezoid(pt_pck, thresholds) / (thresholds[-1] - thresholds[0])

        cli_summary_list = []
        for k in self.cli_names:
            sub = df_cl_raw[[f'{k}_gt_exists', f'{k}_pd_exists', f'{k}_Err_orig', f'{k}_Err_dark']].copy()
            tp = (sub[f'{k}_gt_exists'] == True) & (sub[f'{k}_pd_exists'] == True)
            fn = (sub[f'{k}_gt_exists'] == True) & (sub[f'{k}_pd_exists'] == False)
            fp = (sub[f'{k}_gt_exists'] == False) & (sub[f'{k}_pd_exists'] == True)
            m_no_gt = (sub[f'{k}_gt_exists'] == False).sum()

            matched_errs_orig = sub.loc[tp, f'{k}_Err_orig'].dropna()
            matched_errs_dark = sub.loc[tp, f'{k}_Err_dark'].dropna()

            cli_summary_list.append({
                'Indicator':                    k,
                'Recall (%)':                   (tp.sum() / (tp.sum() + fn.sum()) * 100) if (tp.sum() + fn.sum()) > 0 else 0,
                'UDR (%)':                      (fp.sum() / m_no_gt * 100) if m_no_gt > 0 else 0,
                'Diagnostic Yield (%)':         (tp.sum() / total_imgs * 100) if total_imgs > 0 else 0,
                'Clinical Pass Rate (3°)_orig': (matched_errs_orig < 3.0).mean() * 100 if len(matched_errs_orig) > 0 else 0,
                'Clinical Pass Rate (3°)_dark': (matched_errs_dark < 3.0).mean() * 100 if len(matched_errs_dark) > 0 else 0,
                'Mean Error_orig':              matched_errs_orig.mean(),
                'Mean Error_dark':              matched_errs_dark.mean(),
                'STD_orig':                     matched_errs_orig.std(),
                'STD_dark':                     matched_errs_dark.std(),
            })

        return {
            'PCK_AUC_orig':    auc_orig,
            'PCK_AUC_dark':    auc_dark,
            'Point_AUCs_dark': point_auc_dark_map,
            'df_cli_summary':  pd.DataFrame(cli_summary_list).set_index('Indicator')
        }

    def image_preprocessing(self, img_gray):
        """
        輸入與輸出皆為單張灰階 NumPy 矩陣。
        完美相容單兵與 Ensemble 集成系統。
        """
        # A. Anisotropic Diffusion Sharpening (Perona-Malik)
        if self.best_params.get('use_adsharpen'):
            n_iter = self.best_params['ads_n_iter']
            kappa = self.best_params['ads_kappa']
            strength = self.best_params['ads_strength']
            
            img_float = img_gray.astype(np.float32)
            diffused = img_float.copy()
            gamma = 0.1

            for _ in range(n_iter):
                dN = np.zeros_like(diffused); dS = np.zeros_like(diffused)
                dE = np.zeros_like(diffused); dW = np.zeros_like(diffused)

                dN[:-1, :] = diffused[1:, :] - diffused[:-1, :]
                dS[1:, :] = diffused[:-1, :] - diffused[1:, :]
                dE[:, :-1] = diffused[:, 1:] - diffused[:, :-1]
                dW[:, 1:] = diffused[:, :-1] - diffused[:, 1:]

                cN = np.exp(-(dN / kappa) ** 2)
                cS = np.exp(-(dS / kappa) ** 2)
                cE = np.exp(-(dE / kappa) ** 2)
                cW = np.exp(-(dW / kappa) ** 2)

                diffused += gamma * (cN*dN + cS*dS + cE*dE + cW*dW)

            detail = img_float - diffused
            img_gray = np.clip(diffused + detail * strength, 0, 255).astype(np.uint8)

        # B. CLAHE 影像增強
        if self.best_params.get('use_clahe'):
            clahe = cv2.createCLAHE(
                clipLimit=self.best_params['clahe_clip'],
                tileGridSize=(self.best_params['clahe_tile'], self.best_params['clahe_tile'])
            )
            img_gray = clahe.apply(img_gray)

        return img_gray

    def _plot_summary_recall_mre(self, df_pt_raw, save_path):
        """生成 Recall 和 MRE 的摘要圖"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Recall 圖
        recall_data = []
        for name in self.kpt_names:
            sub = df_pt_raw[df_pt_raw['Point'] == name]
            tp = sub[sub['status'] == 'TP']
            gt_count = sub['gt_exists'].sum()
            recall = len(tp) / gt_count * 100 if gt_count > 0 else 0
            recall_data.append(recall)
        
        axes[0].bar(self.kpt_names, recall_data, color='steelblue')
        axes[0].set_ylabel('Recall (%)')
        axes[0].set_title('Point-wise Recall')
        axes[0].set_ylim([0, 105])
        for i, v in enumerate(recall_data):
            axes[0].text(i, v + 2, f'{v:.1f}%', ha='center', fontsize=9)
        
        # MRE_dark 圖
        mre_dark_data = []
        for name in self.kpt_names:
            sub = df_pt_raw[df_pt_raw['Point'] == name]
            tp = sub[sub['status'] == 'TP']
            mre = tp['dist_dark'].mean() if len(tp) > 0 else np.nan
            mre_dark_data.append(mre if not np.isnan(mre) else 0)
        
        axes[1].bar(self.kpt_names, mre_dark_data, color='coral')
        axes[1].set_ylabel('MRE (px)')
        axes[1].set_title('Mean Radial Error (DARK)')
        for i, v in enumerate(mre_dark_data):
            if v > 0:
                axes[1].text(i, v + 0.3, f'{v:.1f}', ha='center', fontsize=9)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(str(save_path), dpi=150, bbox_inches='tight')
        plt.close(fig)

    def _plot_detailed_results(self, df_pt_raw, save_path):
        """生成詳細分布圖"""
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.ravel()
        
        for idx, name in enumerate(self.kpt_names):
            sub = df_pt_raw[df_pt_raw['Point'] == name]
            tp = sub[sub['status'] == 'TP']
            
            if len(tp) > 0:
                axes[idx].hist(tp['dist_dark'].dropna(), bins=15, color='steelblue', alpha=0.7, edgecolor='black')
                axes[idx].axvline(tp['dist_dark'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {tp["dist_dark"].mean():.2f}px')
                axes[idx].set_xlabel('Error (px)')
                axes[idx].set_ylabel('Frequency')
                axes[idx].set_title(name)
                axes[idx].legend()
            else:
                axes[idx].text(0.5, 0.5, 'No Data', ha='center', va='center', transform=axes[idx].transAxes)
                axes[idx].set_title(name)
        
        plt.tight_layout()
        plt.savefig(str(save_path), dpi=150, bbox_inches='tight')
        plt.close(fig)
# =========================================================================
# 🎯 2. 子類別一：單兵實驗評估器 (完全維持原本的 ROI 輸入輸出邏輯)
# =========================================================================
class FetalAcademicEvaluator(FetalGeometryBase):
    def evaluate_folder(self, model, img_dir, label_dir, model_type='yolo',
                        fold_idx=1, version=1, save_dir='result'):
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        (save_path / "worst_cases").mkdir(exist_ok=True)
        (save_path / "better_cases").mkdir(exist_ok=True)

        pt_records, cl_records = [], []
        img_paths = sorted([p for p in Path(img_dir).iterdir()
                            if p.suffix.lower() in ['.png', '.jpg']])
        total_imgs = len(img_paths)

        label_path_obj = Path(label_dir)
        is_coco_json = label_path_obj.is_file() and label_path_obj.suffix.lower() == '.json'

        if is_coco_json:
            self._build_coco_cache(label_path_obj)

        for p in tqdm(img_paths, desc=f"[{model_type}] Fold {fold_idx}"):
            img = cv2.imread(str(p))
            if img is None: continue
            h, w = img.shape[:2]

            # 標籤讀取
            if is_coco_json:
                fname = p.name
                if fname not in self._coco_cache:
                    continue
                ann  = self._coco_cache[fname]
                kpts_raw = np.array(ann['keypoints']).reshape(-1, 3)
                gt_px  = kpts_raw[:, :2].astype(np.float32)
                gt_vis = kpts_raw[:, 2].astype(np.float32)
                #d_norm = np.sqrt(w**2 + h**2) * 0.05
                d_norm = np.sqrt(w**2 + h**2)
                
            else:
                target_label = label_path_obj / (p.stem + ".txt")
                if not target_label.exists():
                    target_label = label_path_obj / (p.stem + ".json")
                if not target_label.exists():
                    continue
                gt_px, gt_vis, d_norm = self._load_label(target_label, w, h)

            # 模型推論
            det_success = 0
            if 'yolo' in model_type.lower():
                out = model.predict(img, verbose=False, conf=self.conf_threshold)[0]
                if len(out.boxes) > 0:
                    det_success = 1
                    pred_px      = out.keypoints.xy[0].cpu().numpy()
                    pred_px_dark = pred_px.copy()
                    pd_vis       = (out.keypoints.conf[0].cpu().numpy() > self.conf_threshold).astype(float)
                else:
                    pred_px = pred_px_dark = np.zeros((8, 2))
                    pd_vis  = np.zeros(8)
            else:
                res_dict     = model.predict(img)
                pred_px      = res_dict['orig']
                pred_px_dark = res_dict['dark']
                pd_vis       = np.ones(8)
                det_success  = 1

            # 點位紀錄
            img_mres, img_mres_dark = [], []
            for i in range(8):
                has_gt = gt_vis[i] > 0
                has_pd = pd_vis[i] > 0
                dist_orig = np.linalg.norm(pred_px[i] - gt_px[i])      if (has_gt and has_pd) else np.nan
                dist_dark = np.linalg.norm(pred_px_dark[i] - gt_px[i]) if (has_gt and has_pd) else np.nan
                pt_records.append({
                    'Point':      self.kpt_names[i],
                    'Image':      p.name,
                    'dist':       dist_orig,
                    'dist_dark':  dist_dark,
                    'gt_exists':  has_gt,
                    'pd_exists':  has_pd,
                    'd_norm':     d_norm,
                    'status':     'TP' if (has_gt and has_pd) else ('FP' if has_pd else 'FN'),
                    'nme':        dist_orig / d_norm if not np.isnan(dist_orig) else np.nan,
                    'nme_dark':   dist_dark / d_norm if not np.isnan(dist_dark) else np.nan,
                    'mse':        dist_orig**2        if not np.isnan(dist_orig) else np.nan,
                    'mse_dark':   dist_dark**2        if not np.isnan(dist_dark) else np.nan,
                    'vis':        pd_vis[i]
                })
                if has_gt and has_pd:
                    img_mres.append(dist_orig)
                    img_mres_dark.append(dist_dark)

            # 臨床指標紀錄
            pd_cli_orig = self._get_clinical_indicators(pred_px,      pd_vis)
            pd_cli_dark = self._get_clinical_indicators(pred_px_dark,  pd_vis)
            gt_cli      = self._get_clinical_indicators(gt_px,        gt_vis)

            cl_entry = {
                'Image':    p.name,
                'APD_orig': np.mean(img_mres)      if img_mres      else np.nan,
                'APD_dark': np.mean(img_mres_dark) if img_mres_dark else np.nan,
            }
            for k in self.cli_names:
                has_gt_cli   = not np.isnan(gt_cli[k])
                has_pd_orig  = not np.isnan(pd_cli_orig[k])
                has_pd_dark  = not np.isnan(pd_cli_dark[k])
                err_orig     = abs(pd_cli_orig[k] - gt_cli[k]) if (has_gt_cli and has_pd_orig) else np.nan
                err_dark     = abs(pd_cli_dark[k] - gt_cli[k]) if (has_gt_cli and has_pd_dark) else np.nan
                cl_entry.update({
                    f'{k}_GT':        gt_cli[k],
                    f'{k}_Pred_orig': pd_cli_orig[k],
                    f'{k}_Pred_dark': pd_cli_dark[k],
                    f'{k}_Err_orig':  err_orig,
                    f'{k}_Err_dark':  err_dark,
                    f'{k}_gt_exists': has_gt_cli,
                    f'{k}_pd_exists': has_pd_orig,
                })
            cl_records.append(cl_entry)

# --- 原始 Worst case 判定邏輯維持不變 ---
            apd_dark = cl_entry.get('APD_dark', np.nan)
            is_worst = det_success == 0 or (not np.isnan(apd_dark) and apd_dark > 15)
            for k in ['FMF', 'FMA', 'IFA']:
                err_dark = cl_entry.get(f'{k}_Err_dark', np.nan)
                if (not np.isnan(err_dark) and err_dark > 10) or (cl_entry.get(f'{k}_gt_exists') != cl_entry.get(f'{k}_pd_exists')):
                    is_worst = True

            # ── 1. 原本的對比圖存圖邏輯 (Worst / Better Cases) ──
            vis_img = img.copy()
            self._draw_clinical_geometry(vis_img, gt_px,       gt_vis, self.color_gt)
            self._draw_clinical_geometry(vis_img, pred_px_dark, pd_vis, self.color_pd)
            for i in range(8):
                if gt_vis[i] > 0:
                    cv2.circle(vis_img, (int(round(gt_px[i][0])), int(round(gt_px[i][1]))),
                                3, self.color_gt, -1, cv2.LINE_AA)
                if pd_vis[i] > 0:
                    cv2.circle(vis_img, (int(round(pred_px_dark[i][0])), int(round(pred_px_dark[i][1]))),
                                3, self.color_pd, -1, cv2.LINE_AA)
            
            f1_x, f2_x = gt_px[0][0], gt_px[1][0]
            start_x = w - 150 if f1_x > f2_x else 15
            font, ts, iy = cv2.FONT_HERSHEY_SIMPLEX, 0.35, 25
            cv2.putText(vis_img, f"IMG: {p.name}",        (start_x, iy),    font, ts, (255,255,255), 1, cv2.LINE_AA)
            cv2.putText(vis_img, "GT=Yellow, PD=Blue",    (start_x, iy+15), font, ts, (255,255,255), 1, cv2.LINE_AA)
            iy += 35
            for k in self.cli_names:
                ev = cl_entry.get(f'{k}_Err_dark', np.nan)
                if not np.isnan(ev):
                    unit = "deg" if k != 'PL_Dist' else "px"
                    cv2.putText(vis_img, f"{k} Err: {ev:.1f}{unit}", (start_x, iy), font, ts, (0,255,0), 1, cv2.LINE_AA)
                    iy += 15
            
            if is_worst:
                cv2.imwrite(str(save_path / "worst_cases" / f"worst_{model_type}_{p.stem}.png"), vis_img)
            else:
                cv2.imwrite(str(save_path / "better_cases" / f"{model_type}_{p.stem}.png"), vis_img)

            # ── 2. ✨ 新增：純 GT 角度影像輸出邏輯 ──
            # 自動建立 gt_cases 資料夾
            gt_folder = save_path / "gt_cases"
            gt_folder.mkdir(parents=True, exist_ok=True)
            
            gt_only_img = img.copy()
            # 只畫上醫生標註的 GT 線段與圓點
            self._draw_clinical_geometry(gt_only_img, gt_px, gt_vis, self.color_gt)
            for i in range(8):
                if gt_vis[i] > 0:
                    cv2.circle(gt_only_img, (int(round(gt_px[i][0])), int(round(gt_px[i][1]))),
                                3, self.color_gt, -1, cv2.LINE_AA)
            
            # 動態呼叫你類別內部的公式，直接算出「真實 GT 角度與距離」
            gt_indicators = self._get_clinical_indicators(gt_px, gt_vis)
            
            # 文字輸出排版
            iy_gt = 25
            cv2.putText(gt_only_img, f"IMG: {p.name}", (start_x, iy_gt), font, ts, (255,255,255), 1, cv2.LINE_AA)
            cv2.putText(gt_only_img, "Ground Truth Labels", (start_x, iy_gt+15), font, ts, (0,255,255), 1, cv2.LINE_AA)
            iy_gt += 35
            
            for k in self.cli_names:
                gt_val = gt_indicators.get(k, np.nan)
                if not np.isnan(gt_val):
                    unit = "deg" if k != 'PL_Dist' else "px"
                    # 畫面直接寫上真實角度（如 FMA: 63.1deg），而非原本的誤差
                    cv2.putText(gt_only_img, f"{k}: {gt_val:.1f}{unit}", (start_x, iy_gt), font, ts, (255,255,255), 1, cv2.LINE_AA)
                    iy_gt += 15
                    
            # 儲存純 GT 臨床圖
            cv2.imwrite(str(gt_folder / f"gt_{p.stem}.png"), gt_only_img)

        # 數據彙整
        df_pt_raw = pd.DataFrame(pt_records)
        df_cl_raw = pd.DataFrame(cl_records)
        advanced  = self.get_advanced_metrics(df_pt_raw, df_cl_raw)

        df_cli_summary = self._append_stats_rows(advanced['df_cli_summary'])
        print(f"System PCK AUC (DARK): {advanced['PCK_AUC_dark']:.4f}")

        pt_stats = []
        for name in self.kpt_names:
            sub = df_pt_raw[df_pt_raw['Point'] == name]
            tp  = sub[sub['status'] == 'TP']
            tp_count  = len(tp)
            gt_count  = sub['gt_exists'].sum()
            pd_count  = (sub['pd_exists'] == True).sum()
            m_gt_abs  = (sub['gt_exists'] == False).sum()
            rec  = tp_count / gt_count * 100 if gt_count > 0 else 0
            prec = tp_count / pd_count * 100 if pd_count > 0 else 0
            f1   = 2*rec*prec/(rec+prec) if (rec+prec) > 0 else 0
            pt_stats.append({
                'Point':                       name,
                'Detection Rate (%)':          pd_count / total_imgs * 100,
                'Recall (%)':                  rec,
                'Precision (%)':               prec,
                'F1-Score (%)':                f1,
                'Missing Rate (%)':            (sub['status']=='FN').sum() / gt_count * 100 if gt_count > 0 else 0,
                'UDR (%)':                     (sub['status']=='FP').sum() / m_gt_abs * 100 if m_gt_abs > 0 else 0,
                'Point_AUC':                   advanced['Point_AUCs_dark'].get(name, 0),
                'NME_orig':                    sub['nme'].dropna().mean(),
                'NME_dark':                    sub['nme_dark'].dropna().mean(),
                'cMRE (px)':                   tp['dist'].mean()      if tp_count > 0 else np.nan,
                'cMRE_dark (px)':              tp['dist_dark'].mean() if tp_count > 0 else np.nan,
                'Improvement (%)':             (tp['dist'].mean() - tp['dist_dark'].mean()) / tp['dist'].mean() * 100
                                               if tp_count > 0 and tp['dist'].mean() > 0 else 0,
                'STD (Matched)':               tp['dist'].std() if tp_count > 1 else 0.0,
                'MAE':                         sub['dist'].dropna().mean(),
                'MSE':                         sub['mse'].dropna().mean(),
                'PCK@0.05 (System) (%)':       ((sub['status']=='TP') & (sub['dist'] < sub['d_norm']*self.pck_threshold)).sum()
                                               / gt_count * 100 if gt_count > 0 else 0,
                'PCK@0.05 (Det-only) (%)':     (tp['dist'] < tp['d_norm']*self.pck_threshold).mean() * 100 if tp_count > 0 else 0,
            })

        df_pt_summary  = pd.DataFrame(pt_stats)
        df_mre_detail  = self._append_stats_rows(
            df_pt_raw.pivot(index='Image', columns='Point', values='dist')[self.kpt_names])
        df_mre_dark    = self._append_stats_rows(
            df_pt_raw.pivot(index='Image', columns='Point', values='dist_dark')[self.kpt_names])
        df_cl_detail   = self._append_stats_rows(df_cl_raw.set_index('Image'))

        self._plot_summary_recall_mre(df_pt_raw,  save_path / f"{model_type}_Summary_Recall_MRE.png")
        self._plot_detailed_results(df_pt_raw,    save_path / f"{model_type}_Detailed_Distributions.png")

        report_name = f"{model_type}_Fold{fold_idx}_Report_V{version}.xlsx"
        with pd.ExcelWriter(save_path / report_name) as writer:
            summary_df = pd.DataFrame([
                {'Metric': 'System_PCK_AUC_Original', 'Value': advanced['PCK_AUC_orig']},
                {'Metric': 'System_PCK_AUC_DARK',     'Value': advanced['PCK_AUC_dark']},
                {'Metric': 'Mean_Improvement (%)',     'Value': df_pt_summary['Improvement (%)'].mean()},
            ])
            summary_df.to_excel(writer, sheet_name="Overall_Summary",              index=False)
            df_pt_summary.to_excel(writer, sheet_name="Point_Metrics_Summary",     index=False)
            df_cli_summary.to_excel(writer, sheet_name="Clinical_Indicators_Summary")
            df_mre_detail.to_excel(writer,  sheet_name="MRE_Per_Image_Orig")
            df_mre_dark.to_excel(writer,    sheet_name="MRE_Per_Image_DARK")
            df_cl_detail.to_excel(writer,   sheet_name="Clinical_Details_Raw")
        print(f"Report saved: {save_path / report_name}")



# =========================================================================
# 🔮 3. 子類別二：進階臨床專家集成系統 (全圖尺度逆投影 ＋ 自動疾病初篩 ＋ 8點位追蹤)
# =========================================================================

class FetalClinicalEnsembleSystem(FetalGeometryBase):
    def detect_special_disease(self, indicators_dict):
        """
        醫學文獻完全體診斷系統 (精準邊界版)：
        1. 3個角度（FMF, FMA, IFA）同步全診。
        2. 正常/有病區間交集 -> 輸出 "possible"。
        3. 正常/有病區間皆未包含的盲區 -> 輸出 "Potential Anomaly"。
        """
        fmf = indicators_dict.get('FMF', np.nan)
        fma = indicators_dict.get('FMA', np.nan)
        ifa = indicators_dict.get('IFA', np.nan)
        
        alerts = []

        # ── 1. FMF 診斷 (正常 78.8~87.0 | T21 87.1~97.5) ──
        if not np.isnan(fmf):
            is_normal = (78.8 <= fmf <= 87.0)
            is_anomaly = (87.1 <= fmf <= 97.5)
            
            if is_anomaly and is_normal:
                alerts.append("FMF angle is enlarged, Trisomy 21 possible")
            elif is_anomaly:
                alerts.append("FMF angle is significantly enlarged, Suspected Trisomy 21")
            elif is_normal:
                pass  # 落在純淨安全區，不報警
            else:
                # 既不在正常，也不在已知疾病區間（大於 97.5 或小於 78.8）
                direction = "enlarged" if fmf > 87.0 else "decreased"
                alerts.append(f"FMF angle is {direction}, Potential Anomaly")

        # ── 2. FMA 診斷 (正常 68.01~78.03 | T18 59.18~68.72) ──
        if not np.isnan(fma):
            is_normal = (68.01 <= fma <= 78.03)
            is_anomaly = (59.18 <= fma <= 68.72)
            
            if is_anomaly and is_normal:
                alerts.append("FMA angle is decreased, Trisomy 18 possible")
            elif is_anomaly:
                alerts.append("FMA angle is significantly decreased, Suspected Trisomy 18")
            elif is_normal:
                pass
            else:
                # 既不在正常，也不在已知疾病區間（大於 78.03 或小於 59.18）
                direction = "enlarged" if fma > 78.03 else "decreased"
                alerts.append(f"FMA angle is {direction}, Potential Anomaly")

        # ── 3. IFA 診斷 (正常 74.75~82.98 | T21 66.63~81.59 | T18 62.80~76.96) ──
        if not np.isnan(ifa):
            # 優先攔截小頷畸形
            #if ifa < 50.0:
                #alerts.append("IFA angle is decreased, Suspected Micrognathia")
            #else:
            is_normal = (74.75 <= ifa <= 82.98)
            is_t21 = (66.63 <= ifa <= 81.59)
            is_t18 = (62.80 <= ifa <= 76.96)
            is_any_anomaly = (is_t21 or is_t18)
            
            # 狀況一：既在正常，也在異常 (交集灰色區)
            if is_normal and is_any_anomaly:
                possible_diseases = []
                if is_t21: possible_diseases.append("Trisomy 21")
                if is_t18: possible_diseases.append("Trisomy 18")
                alerts.append(f"IFA angle is decreased, { ' or '.join(possible_diseases) } possible")
            
            # 狀況二：不在正常，但在異常 (疾病純淨確診區)
            elif not is_normal and is_any_anomaly:
                if is_t18 and not is_t21:
                    alerts.append("IFA angle is decreased, Suspected Trisomy 18")
                else:
                    alerts.append("IFA angle is decreased, Suspected Trisomy 18/21")
                    
            # 狀況三：在正常的純淨安全區
            elif is_normal and not is_any_anomaly:
                pass
            
            # 狀況四：既不在正常，也不在任何異常區間 (盲區邊緣值判定)
            else:
                direction = "enlarged" if ifa > 82.98 else "decreased"
                alerts.append(f"IFA angle is {direction}, Potential Anomaly")

        # ── 4. 決策輸出 ──
        if alerts:
            return " | ".join(alerts)
        return "Normal"

    def _plot_ensemble_comparison_grid(self, img_raw, fold_data_list, final_coords, final_vis, disease_status, gt_data, save_path, img_enhanced=None):
        """
        終極相容隔離版 6宮格對照圖：
        1. 智慧解包機制：完美相容傳入的 fold_global_coords_list 矩陣列表，徹底消除 'tuple' 轉型與點位隱形地雷。
        2. 獨立局部小畫布隔離機制：利用獨立記憶體單元繪圖，強迫延伸線在單圖邊界內斷開，100% 絕跡黃色 X 交叉線污染。
        """
        # 🛡️ 核心校正：如果傳入的原始原圖只有單通道，實時拉回 3 通道 BGR 規格
        if len(img_raw.shape) == 2:
            img_raw = cv2.cvtColor(img_raw, cv2.COLOR_GRAY2BGR)
            
        h, w = img_raw.shape[:2]
        grid_rows, grid_cols = 2, 3
        thumb_h, thumb_w = h, w
        # 建立大畫布
        canvas = np.zeros((grid_rows * thumb_h, grid_cols * thumb_w, 3), dtype=np.uint8)
        def safe_to_int_pt(pt):
            """安全將 NumPy 座標或浮點數矩陣轉換為 cv2 專用的標準 int 元組 (x, y)，並限制在單張子圖內部"""
            try:
                x, y = float(pt[0]), float(pt[1])
                if np.isnan(x) or np.isnan(y) or np.isinf(x) or np.isinf(y):
                    return None
                # 嚴格限制在單張子圖像素範圍 [0, w-1] 和 [0, h-1] 內
                x_c = int(np.clip(round(x), 0, w - 1))
                y_c = int(np.clip(round(y), 0, h - 1))
                return (x_c, y_c)
            except:
                return None
        
        def draw_geometry_on_image(img, coords, vis_mask, color, thickness=1):
            
            if coords is None or vis_mask is None: return
            
            # 強制轉換為標準 numpy 浮點數矩陣，防範 Tuple 或 List 型態干擾
            coords = np.array(coords, dtype=np.float32)
            vis_mask = np.array(vis_mask, dtype=np.float32)
            
            def draw_extended_line(idx1, idx2):
                """在完全隔離的獨立子圖內部，安全地畫出解剖幾何雙向延伸線"""
                if idx1 < len(vis_mask) and idx2 < len(vis_mask) and vis_mask[idx1] > 0 and vis_mask[idx2] > 0:
                    p1, p2 = coords[idx1], coords[idx2]
                    if np.isnan(p1).any() or np.isnan(p2).any(): return
                    
                    direction = p2 - p1
                    norm = np.linalg.norm(direction)
                    if norm > 1e-4:
                        # 雙向發射幾何延伸線 (限制在隔離小圖內部)
                        ext_p1 = p1 - (direction / norm) * 2000
                        ext_p2 = p2 + (direction / norm) * 2000
                        
                        pt1 = safe_to_int_pt(ext_p1)
                        pt2 = safe_to_int_pt(ext_p2)
                        
                        if pt1 is not None and pt2 is not None:
                            cv2.line(img, pt1, pt2, color, thickness, cv2.LINE_AA)
            
            # A. 繪製四條主解剖延伸線 (Forehead, Palate, Face, Profile)
            #draw_extended_line(0, 1)
            #draw_extended_line(3, 4)
            #draw_extended_line(5, 7)
            #draw_extended_line(2, 6)
            
            # B. 繪製 Nasion 垂直解剖法線
            # if len(vis_mask) >= 3 and all(vis_mask[[0, 1, 2]] > 0):
            #     p0, p1, p2 = coords[0], coords[1], coords[2]
            #     if not (np.isnan(p0).any() or np.isnan(p1).any() or np.isnan(p2).any()):
            #         v_fore = p1 - p0
            #         v_norm = np.array([-v_fore[1], v_fore[0]], dtype=np.float32)
            #         v_norm_len = np.linalg.norm(v_norm)
            #         if v_norm_len > 1e-4:
            #             ext_p_norm1 = p2 - (v_norm / v_norm_len) * 2000
            #             ext_p_norm2 = p2 + (v_norm / v_norm_len) * 2000
            #             pt1, pt2 = safe_to_int_pt(ext_p_norm1), safe_to_int_pt(ext_p_norm2)
            #             if pt1 is not None and pt2 is not None:
            #                 cv2.line(img, pt1, pt2, color, thickness, cv2.LINE_AA)
            
            # # C. 繪製 PL_Dist 垂直投影對照線
            # if len(vis_mask) >= 7 and all(vis_mask[[0, 2, 6]] > 0):
            #     p0, p2, p6 = coords[0], coords[2], coords[6]
            #     if not (np.isnan(p0).any() or np.isnan(p2).any() or np.isnan(p6).any()):
            #         v26 = p6 - p2
            #         v26_sq = np.dot(v26, v26)
            #         if v26_sq > 1e-4:
            #             proj_pt = p2 + (np.dot(p0 - p2, v26) / v26_sq) * v26
            #             pt1, pt2 = safe_to_int_pt(p0), safe_to_int_pt(proj_pt)
            #             if pt1 is not None and pt2 is not None:
            #                 cv2.line(img, pt1, pt2, color, 1, cv2.LINE_AA)
            
            # D. 刷上 8 個實體特徵關鍵點
            for i in range(min(8, len(vis_mask))):
                if vis_mask[i] > 0 and not np.isnan(coords[i]).any():
                    pt = safe_to_int_pt(coords[i])
                    if pt is not None:
                        cv2.circle(img, pt, 4, color, -1, cv2.LINE_AA)

        tasks = [("raw", img_raw, save_path)]
        
        if img_enhanced is not None:
            # 建立影像處理增強版的專屬儲存路徑（修改檔名開頭為 grid_enhanced_）
            if len(img_enhanced.shape) == 2:
                img_enhanced = cv2.cvtColor(img_enhanced, cv2.COLOR_GRAY2BGR)
            save_path_obj = Path(save_path)
            # 🎯 修正：保留前面的 grid_comparison_ 開頭，直接在主檔名 (.stem) 後面黏上 _ori，再補回副檔名 (.suffix)
            ori_save_path = save_path_obj.parent / f"{save_path_obj.stem}_ori{save_path_obj.suffix}"
            tasks.append(("enhanced", img_enhanced, ori_save_path))
            #enhanced_save_path = save_path_obj.parent / f"grid_enhanced_{save_path_obj.name.replace('grid_comparison_', '')}"
            #tasks.append(("enhanced", img_enhanced, enhanced_save_path))
            
        for mode_name, current_base_img, current_save_path in tasks:
            canvas = np.zeros((grid_rows * thumb_h, grid_cols * thumb_w, 3), dtype=np.uint8)
            
            # 1. 隔離處理 5 個 Fold 的專家對照子圖
            for f_idx in range(5):
                row, col = f_idx // grid_cols, f_idx % grid_cols
                y_start, x_start = row * thumb_h, col * thumb_w
                
                # 使用當前指定的底圖進行 copy()，達到物理記憶體隔離
                single_thumb = current_base_img.copy()
                
                fold_item = fold_data_list[f_idx]
                if isinstance(fold_item, tuple) and len(fold_item) == 2:
                    f_coords, _ = fold_item
                else:
                    f_coords = fold_item
                    
                f_coords = np.array(f_coords, dtype=np.float32)
                f_vis = ((np.abs(f_coords).sum(axis=1) > 1e-4) & (~np.isnan(f_coords).any(axis=1))).astype(np.float32)
                
                # 繪製單兵預測 (亮黃色)
                draw_geometry_on_image(single_thumb, f_coords, f_vis, (255, 200, 0), thickness=1)
                
                # 同步繪製 Ground Truth (橘紅色)
                if gt_data is not None:
                    if isinstance(gt_data, tuple) and len(gt_data) == 2:
                        gt_coords, gt_vis = gt_data
                    else:
                        gt_coords = gt_data
                        gt_vis = ((np.abs(np.array(gt_coords)).sum(axis=1) > 1e-4)).astype(np.float32)
                    draw_geometry_on_image(single_thumb, np.array(gt_coords), np.array(gt_vis), (0, 165, 255), thickness=1)
                
                mode_label = " (Raw)" if mode_name == "raw" else " (Enhanced)"
                cv2.putText(single_thumb, f"Expert: Fold {f_idx+1}{mode_label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
                canvas[y_start:y_start+thumb_h, x_start:x_start+thumb_w] = single_thumb

            # 2. 隔離處理右下角 Ensemble 集成融合最終子圖
            row, col = (grid_rows - 1), (grid_cols - 1)
            y_start, x_start = row * thumb_h, col * thumb_w
            
            ensemble_thumb = current_base_img.copy()
            
            # 繪製融合集成幾何線（亮綠色）
            draw_geometry_on_image(ensemble_thumb, np.array(final_coords), np.array(final_vis), (0, 255, 0), thickness=1)
            if gt_data is not None:
                if isinstance(gt_data, tuple) and len(gt_data) == 2:
                    gt_coords, gt_vis = gt_data
                else:
                    gt_coords = gt_data
                    gt_vis = ((np.abs(np.array(gt_coords)).sum(axis=1) > 1e-4)).astype(np.float32)
                draw_geometry_on_image(ensemble_thumb, np.array(gt_coords), np.array(gt_vis), (0, 165, 255), thickness=1)
            
            title_color = (0, 0, 255) if "Suspected" in disease_status else (0, 255, 0)
            cv2.putText(ensemble_thumb, f"Ensemble: {disease_status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, title_color, 2, cv2.LINE_AA)
            canvas[y_start:y_start+thumb_h, x_start:x_start+thumb_w] = ensemble_thumb
            
            # 3. 全局大圖圖例刷底與實體寫入
            cv2.putText(canvas, "Legend: Green=Ensemble, Yellow=Fold, Orange=GT", (20, grid_rows * thumb_h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            
            save_path_obj = Path(current_save_path)
            save_path_obj.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_path_obj), canvas)

    def _ensemble_keypoints_core(self, fold_pts_orig, fold_pts_dark, strategy='kmeans'):
        """
        解耦核心：獨立的關鍵點多兵幾何集成中樞
        strategy: 'mean'   -> 傳統算術平均
                  'kmeans' -> K-Means 自適應噪訊清洗平均
        """
        pred_px = np.zeros((8, 2), dtype=np.float32)
        pred_px_dark = np.zeros((8, 2), dtype=np.float32)
        pd_vis = np.zeros(8, dtype=np.float32)
        point_votes = np.zeros(8, dtype=np.float32)

        from sklearn.cluster import KMeans
        sheet_names = [
        'Trace_forehead_1', 'Trace_forehead_2', 'Trace_nasion', 
        'Trace_palate_1', 'Trace_palate_2', 'Trace_upper_lip', 
        'Trace_mandible', 'Trace_mentum_tip'
        ]
        for i in range(8):
            raw_pts = np.array(fold_pts_orig[i], dtype=np.float32)
            raw_pts_dark = np.array(fold_pts_dark[i], dtype=np.float32)
            v_count = len(raw_pts)
            point_votes[i] = v_count

            if v_count >= 3:  # 至少 3 個專家同意的基礎投票鎖
                if strategy == 'kmeans' and v_count >= 4:
                    # ── 🟢 策略一：K-Means 聚類洗噪 ──
                    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10).fit(raw_pts)
                    labels = kmeans.labels_
                    count_0, count_1 = np.sum(labels == 0), np.sum(labels == 1)
                    
                    majority_label = 0 if count_0 >= count_1 else 1
                    passed_indices = np.where(labels == majority_label)[0]
                    
                    if len(passed_indices) >= 2:
                        pred_px[i] = np.mean(raw_pts[passed_indices], axis=0)
                        pred_px_dark[i] = np.mean(raw_pts_dark[passed_indices], axis=0)
                    else:
                        pred_px[i] = np.mean(raw_pts, axis=0)
                        pred_px_dark[i] = np.mean(raw_pts_dark, axis=0)
                        
                elif strategy == 'median':
                    # ── 🟢 策略二：中位數防禦 (未來想擴充可以直接寫在這) ──
                    pred_px[i] = np.median(raw_pts, axis=0)
                    pred_px_dark[i] = np.median(raw_pts_dark, axis=0)
                    
                if strategy == 'regression_82' or strategy == 'regression_all' :
                    sheet_name = sheet_names[i]
                    if strategy == 'regression_all':
                        model_dir = r"E:\CPJ\thesis_ver2\regression_output_all"
                        pkl_x_path = os.path.join(model_dir, f"{sheet_name}_model_x.pkl")
                        pkl_y_path = os.path.join(model_dir, f"{sheet_name}_model_y.pkl")
                    else:
                        model_dir = r"E:\CPJ\thesis_ver2\regression_output_split_82"
                        pkl_x_path = os.path.join(model_dir, f"{sheet_name}_split_model_x.pkl")
                        pkl_y_path = os.path.join(model_dir, f"{sheet_name}_split_model_y.pkl")
                    
                    
                    # 🎯 經準修正：移除多餘的 Trace_ 前綴，完美對齊 split_model_parameters_and_evaluation 的導出名稱
                    #pkl_x_path = os.path.join(model_dir, f"{sheet_name}_split_model_x.pkl")
                    #pkl_y_path = os.path.join(model_dir, f"{sheet_name}_split_model_y.pkl")
                    
                    # 安全機制：確認模型檔案存在才進行迴歸，防止中斷
                    if os.path.exists(pkl_x_path) and os.path.exists(pkl_y_path):
                        # 1. 讀取儲存好的 X、Y 座標線性回歸專家模型
                        model_x = joblib.load(pkl_x_path)
                        model_y = joblib.load(pkl_y_path)
                        
                        # 2. 準備特徵矩陣 (1, 5)
                        feats_x = raw_pts[:, 0].reshape(1, -1)      
                        feats_y = raw_pts[:, 1].reshape(1, -1)      
                        feats_dark_x = raw_pts_dark[:, 0].reshape(1, -1) 
                        feats_dark_y = raw_pts_dark[:, 1].reshape(1, -1) 
                        
                        # 3. 漏點安全補齊防禦 (Edge 邊緣填充)
                        if feats_x.shape[1] < 5:
                            pad_len = 5 - feats_x.shape[1]
                            feats_x = np.pad(feats_x, ((0,0), (0, pad_len)), 'edge')
                            feats_y = np.pad(feats_y, ((0,0), (0, pad_len)), 'edge')
                            feats_dark_x = np.pad(feats_dark_x, ((0,0), (0, pad_len)), 'edge')
                            feats_dark_y = np.pad(feats_dark_y, ((0,0), (0, pad_len)), 'edge')
                        
                        # 4. 丟入模型進行 Stacking 權重預測修正
                        pred_px[i, 0] = model_x.predict(feats_x)[0]
                        pred_px[i, 1] = model_y.predict(feats_y)[0]
                        
                        pred_px_dark[i, 0] = model_x.predict(feats_dark_x)[0]
                        pred_px_dark[i, 1] = model_y.predict(feats_dark_y)[0]
                    else:
                        # 🛡️ 檔案遺失安全退路
                        print(f"⚠️ 找不到關鍵點 [{sheet_name}] 的模型檔案，自動啟用 mean 備援方案。")
                        pred_px[i] = np.mean(raw_pts, axis=0)
                        pred_px_dark[i] = np.mean(raw_pts_dark, axis=0)
                else:
                    # ── 🟢 策略四：傳統全局平均 (mean) ──
                    pred_px[i] = np.mean(raw_pts, axis=0)
                    pred_px_dark[i] = np.mean(raw_pts_dark, axis=0)
                
                pd_vis[i] = 1.0

        return pred_px, pred_px_dark, pd_vis, point_votes

    def evaluate_folder_ensemble(self, ensemble_models, img_dir, roi_xlsx_path, label_dir=None, model_type='vitpose',ensemble_method='mean', fold_idx="1-5_Ensemble", version=1, save_dir='result', has_ground_truth=True):
        save_path = Path(save_dir); save_path.mkdir(parents=True, exist_ok=True)
        if has_ground_truth: (save_path / "worst_cases").mkdir(exist_ok=True); (save_path / "better_cases").mkdir(exist_ok=True)
        else: (save_path / "blind_predictions").mkdir(exist_ok=True)
        (save_path / "predict_all").mkdir(exist_ok=True)

        df_roi_box = pd.read_excel(roi_xlsx_path); df_roi_box['Image_Name'] = df_roi_box['Image_Name'].astype(str)
        roi_record_map = df_roi_box.set_index('Image_Name').to_dict(orient='index')
        pt_records, cl_records = [], []
        blind_image_summary = []
        img_paths = sorted([p for p in Path(img_dir).iterdir() if p.suffix.lower() in ['.png', '.jpg', '.jpeg']])
        trace_buffers = {kpt_name: [] for kpt_name in self.kpt_names}
        total_imgs = len(img_paths)
        
        if has_ground_truth and label_dir is not None:
            label_path = Path(label_dir)
            if label_path.suffix.lower() == '.json':
                self._build_coco_cache(str(label_path))

        for p in tqdm(img_paths, desc=f"[{model_type}] 5-Fold Ensemble Pipeline"):
            img_raw = cv2.imread(str(p))
            if img_raw is None: continue
            h_raw, w_raw = img_raw.shape[:2]
            if p.name not in roi_record_map: continue
            box_info = roi_record_map[p.name]
            rx1 = max(0, int(round(float(box_info['x1'] ))))
            ry1 = max(0, int(round(float(box_info['y1'] ))))
            rx2 = min(w_raw, int(round(float(box_info['x2']))))
            ry2 = min(h_raw, int(round(float(box_info['y2']))))
            
            # ── 🟢 數據流重組 1：先切再前處理 ──
            img_gray = cv2.cvtColor(img_raw, cv2.COLOR_BGR2GRAY)
            img_enhanced = self.image_preprocessing(img_gray)
            img_roi = img_gray[ry1:ry2, rx1:rx2].copy()
            if img_roi.size == 0: continue
            img_enhanced_roi = self.image_preprocessing(img_roi)
            img_roi_input = cv2.cvtColor(img_enhanced_roi, cv2.COLOR_GRAY2BGR)

            h_roi, w_roi = img_roi_input.shape[:2]
            d_norm = np.sqrt(w_roi**2 + h_roi**2)
            # ── 🟢 數據流重組 1：先對整張原始大圖進行灰階轉換與前處理 ──
            # img_gray = cv2.cvtColor(img_raw, cv2.COLOR_BGR2GRAY)
            # img_enhanced = self.image_preprocessing(img_gray)
            # img_input = cv2.cvtColor(img_enhanced, cv2.COLOR_GRAY2BGR)

            # # ── 🟢 數據流重組 2：從前處理完的大圖中，切出局部 ROI 影像 ──
            # img_roi_input = img_input[ry1:ry2, rx1:rx2].copy()
            # if img_roi_input.size == 0: continue
            
            # # ── 🟢 核心修正 1：在大迴圈內部實時獲取局部 ROI 影像寬高與對角線分母 ──
            # h_roi, w_roi = img_roi_input.shape[:2]
            # d_norm = np.sqrt(w_roi**2 + h_roi**2)

            # ── 🟢 核心修正 2：在大迴圈內部初始化真值安全鎖，徹底杜絕 UnboundLocalError ──
            gt_px = np.zeros((8, 2), dtype=np.float32); gt_vis = np.zeros(8, dtype=np.float32)
            
            if has_ground_truth and label_dir is not None:
                if hasattr(self, '_coco_cache') and p.name in self._coco_cache:
                    ann = self._coco_cache[p.name]
                    kpts = ann.get('keypoints', [])
                    if len(kpts) >= 24:
                        for i in range(8):
                            # 🎯 核心校準：大 JSON 內存為局部絕對像素，直接讀取保持在 ROI 空間！
                            gt_px[i] = [kpts[i*3], kpts[i*3+1]]
                        gt_vis = np.array([kpts[i*3+2] for i in range(8)])
                else:
                    label_path = Path(label_dir)
                    if label_path.is_dir():
                        txt_path = label_path / (p.stem + ".txt")
                        if txt_path.exists():
                            # ── 🟢 核心修正 3：TXT 讀出後手動扣除起點，強迫拉回局部 ROI 空間，確保尺度統一 ──
                            t_px, t_vis, _ = self._load_label(txt_path, w_raw, h_raw)
                            gt_px = t_px - np.array([rx1, ry1])
                            gt_vis = t_vis

            #sum_pred_px = np.zeros((8, 2), dtype=np.float32); sum_pred_px_dark = np.zeros((8, 2), dtype=np.float32); point_votes = np.zeros(8, dtype=np.float32)
            fold_global_coords_list = []

            # ── ❌ 移除舊有的 sum_pred_px 累加初始化 ──
            # sum_pred_px = np.zeros((8, 2)...)
            
            # ── 🟢 改為新增兩個獨立專家點位收集箱 ──
            fold_pts_orig = {idx: [] for idx in range(8)}
            fold_pts_dark = {idx: [] for idx in range(8)}
            fold_global_coords_list = []

            for model in ensemble_models:
                res_dict = model.predict(img_roi_input)
                p_px_roi = res_dict['orig']
                p_px_dark_roi = res_dict['dark']
                
                # 🔴 核心：將個別專家的點位各自裝箱，不急著在迴圈內做加法
                for i in range(8):
                    fold_pts_orig[i].append(p_px_roi[i])
                    fold_pts_dark[i].append(p_px_dark_roi[i])
                
                fold_global_coords_list.append(p_px_dark_roi + np.array([rx1, ry1]))

            # ── 🟢 一鍵解鎖調用：在這裡自由切換 'kmeans'、'mean' 或 'median' ──
            pred_px, pred_px_dark, pd_vis, point_votes = self._ensemble_keypoints_core(
                fold_pts_orig = fold_pts_orig,
                fold_pts_dark = fold_pts_dark,
                strategy      = ensemble_method  
            )

            # 🎯 臨床幾何指標計算一律鎖定在局部 ROI 空間內
            pd_cli_orig = self._get_clinical_indicators(pred_px, pd_vis)
            pd_cli_dark = self._get_clinical_indicators(pred_px_dark, pd_vis)
            gt_cli = self._get_clinical_indicators(gt_px, gt_vis) if has_ground_truth else {k: np.nan for k in self.cli_names}
            disease_status = self.detect_special_disease(pd_cli_dark)

            # 點位紀錄與軌跡追蹤
            for i, kpt_name in enumerate(self.kpt_names):
                has_gt = gt_vis[i] > 0
                has_pd = pd_vis[i] > 0
                dist_orig = np.linalg.norm(pred_px[i] - gt_px[i])      if (has_gt and has_pd) else np.nan
                dist_dark = np.linalg.norm(pred_px_dark[i] - gt_px[i]) if (has_gt and has_pd) else np.nan
                
                pt_records.append({
                    'Point':      kpt_name,
                    'Image':      p.name,
                    'dist':       dist_orig,
                    'dist_dark':  dist_dark,
                    'gt_exists':  has_gt,
                    'pd_exists':  has_pd,
                    'd_norm':     d_norm, # 👈 局部 ROI 對角線分母
                    'status':     'TP' if (has_gt and has_pd) else ('FP' if has_pd else 'FN'),
                    'nme':        dist_orig / d_norm if not np.isnan(dist_orig) else np.nan,
                    'nme_dark':   dist_dark / d_norm if not np.isnan(dist_dark) else np.nan,
                    'mse':        dist_orig**2        if not np.isnan(dist_orig) else np.nan,
                    'mse_dark':   dist_dark**2        if not np.isnan(dist_dark) else np.nan,
                    'vis':        pd_vis[i]
                })

                trace_entry = {'Image_Name': p.name, 'Ensemble_Final_X': pred_px_dark[i][0] + rx1 if pd_vis[i] > 0 else np.nan, 'Ensemble_Final_Y': pred_px_dark[i][1] + ry1 if pd_vis[i] > 0 else np.nan, 'Status': 'TP' if (has_ground_truth and gt_vis[i] > 0 and pd_vis[i] > 0) else 'FN'}
                if has_ground_truth: trace_entry['GT_X'], trace_entry['GT_Y'] = gt_px[i][0] + rx1 if gt_vis[i] > 0 else np.nan, gt_px[i][1] + ry1 if gt_vis[i] > 0 else np.nan
                for f_idx in range(5): trace_entry[f'Fold_{f_idx+1}_X'], trace_entry[f'Fold_{f_idx+1}_Y'] = fold_global_coords_list[f_idx][i][0], fold_global_coords_list[f_idx][i][1]
                trace_buffers[kpt_name].append(trace_entry)

            # ── 🟢 存圖與渲染管線（頂部擴展灰色看板，防遮擋解剖結構） ──
            # 1. 動態建立頂部看板區 (高度設為 80 像素，確保塞得下 DIAG、IMG 與 4 個臨床指標)
            canvas_h = 80
            vis_img = cv2.copyMakeBorder(
                img_raw, 
                top=canvas_h, bottom=0, left=0, right=0, 
                borderType=cv2.BORDER_CONSTANT, 
                value=[45, 45, 45]  # 精緻深灰色調看板 (BGR)
            )
            
            font, ts = cv2.FONT_HERSHEY_SIMPLEX, 0.35
            
            # 🌟 核心幾何座標校準：因為大圖往下拉了 canvas_h，所有畫在圖上的點位與幾何結構必須加上垂直偏移量！
            offset_y = np.array([0, canvas_h])

            if has_ground_truth:
                img_mres, img_mres_dark = [], []
                for i in range(8):
                    if gt_vis[i] > 0 and pd_vis[i] > 0: 
                        img_mres.append(np.linalg.norm(pred_px[i] - gt_px[i]))
                        img_mres_dark.append(np.linalg.norm(pred_px_dark[i] - gt_px[i]))
                
                # 1. 建立基礎日誌字典
                cl_entry = {
                    'Image': p.name, 
                    'APD_orig': np.mean(img_mres) if img_mres else np.nan, 
                    'APD_dark': np.mean(img_mres_dark) if img_mres_dark else np.nan, 
                    'Disease_Diagnosis': disease_status
                }
                
                for k in self.cli_names:
                    has_gt_cli   = not np.isnan(gt_cli[k])
                    has_pd_orig  = not np.isnan(pd_cli_orig[k])
                    has_pd_dark  = not np.isnan(pd_cli_dark[k])
                    cl_entry.update({
                        f'{k}_GT':         gt_cli[k],
                        f'{k}_Pred_orig': pd_cli_orig[k],
                        f'{k}_Pred_dark': pd_cli_dark[k],
                        f'{k}_Err_orig':  abs(pd_cli_orig[k] - gt_cli[k]) if (has_gt_cli and has_pd_orig) else np.nan,
                        f'{k}_Err_dark':  abs(pd_cli_dark[k] - gt_cli[k]) if (has_gt_cli and has_pd_dark) else np.nan,
                        f'{k}_gt_exists': has_gt_cli,
                        f'{k}_pd_exists': has_pd_dark,
                    })
                cl_records.append(cl_entry)

                # =========================================================================
                # 🎯 學術模式修正：先在乾淨原圖上劃線，再擴展灰色看板，完美遮擋穿透線！
                # =========================================================================
                # 建立專門用來劃線的臨時原圖拷貝 (此時還沒有灰色看板)
                line_img = img_raw.copy()
                
                # 計算在「原圖空間」下的絕對像素座標 (拿掉原本公式裡的 + offset_y)
                gt_px_global_raw = gt_px + np.array([rx1, ry1])
                pred_px_dark_global_raw = pred_px_dark + np.array([rx1, ry1])
                
                # 在原圖上劃幾何線條
                self._draw_clinical_geometry(line_img, gt_px_global_raw, gt_vis, self.color_gt, thickness=1)
                self._draw_clinical_geometry(line_img, pred_px_dark_global_raw, pd_vis, self.color_pd, thickness=1)
                
                # 在原圖上畫上關鍵點圓圈
                for i in range(8):
                    if gt_vis[i] > 0: cv2.circle(line_img, (int(round(gt_px_global_raw[i][0])), int(round(gt_px_global_raw[i][1]))), 4, self.color_gt, -1, cv2.LINE_AA)
                    if pd_vis[i] > 0: cv2.circle(line_img, (int(round(pred_px_dark_global_raw[i][0])), int(round(pred_px_dark_global_raw[i][1]))), 4, self.color_pd, -1, cv2.LINE_AA)
                
                # 💥 核心：把劃好所有線、點的原圖「往上擴展」80 像素灰色畫布 (線條在此處被物理截斷！)
                canvas_h = 80
                vis_img = cv2.copyMakeBorder(
                    line_img, 
                    top=canvas_h, bottom=0, left=0, right=0, 
                    borderType=cv2.BORDER_CONSTANT, 
                    value=[45, 45, 45]
                )
                # =========================================================================
                
                # 嚴格判定 Worst Case
                apd_dark_val = cl_entry.get('APD_dark', np.nan)
                is_worst = (point_votes.sum() == 0) or (not np.isnan(apd_dark_val) and apd_dark_val > 15)
                for k in ['FMF', 'FMA', 'IFA']:
                    if not np.isnan(cl_entry.get(f'{k}_Err_dark', np.nan)) and cl_entry.get(f'{k}_Err_dark') > 10: 
                        is_worst = True
                
                # ── 🎨 灰色看板區左欄排版（診斷訊息自動換行版） ──
                # 左欄基礎資訊
                cv2.putText(vis_img, f"IMG: {p.name}", (15, 18), font, ts, (240, 240, 240), 1, cv2.LINE_AA)
                
                diag_text = f"DIAG: {disease_status}"
                diag_color = (100, 255, 100) if disease_status == "Normal" else (100, 100, 255) # 正常綠，異常紅
                
                # 1. 🔍 動態計算剩餘可用像素寬度 (右指標起點 - 左起點 - 30px 空格緩衝)
                rx_start = max(15, w_raw - 320)
                max_allow_width = rx_start - 15 - 30 
                
                # 2. 將診斷訊息依據空格拆成單字，逐字累加測試寬度
                words = diag_text.split(' ')
                lines = []
                current_line = ""
                
                for word in words:
                    # 測試如果補上這個單字，這行會變多寬
                    test_line = f"{current_line} {word}".strip()
                    (w_text, h_text), _ = cv2.getTextSize(test_line, font, ts, 1)
                    
                    if w_text <= max_allow_width:
                        # 沒超出邊界，收納進當前行
                        current_line = test_line
                    else:
                        # 💥 觸發邊界防禦！當前行直接封裝，新單字丟到下一行
                        if current_line: 
                            lines.append(current_line)
                        current_line = word
                if current_line:
                    lines.append(current_line) # 把最後剩下的字打包
                
                # 3. 🎨 依據換行結果進行自適應 Y 軸渲染
                if len(lines) == 1:
                    # 如果只有一行，完美印在正中央
                    cv2.putText(vis_img, lines[0], (15, 38), font, ts, diag_color, 1, cv2.LINE_AA)
                else:
                    # 如果折成了兩行（或更多），動態調整高度，避免字體上下打架
                    iy_diag = 34
                    for line in lines[:3]: # 限制最多顯示三行，防壓到下邊界
                        cv2.putText(vis_img, line, (15, iy_diag), font, ts, diag_color, 1, cv2.LINE_AA)
                        iy_diag += 14 # 行高間距
                
                # 提示底標
                cv2.putText(vis_img, "GT=Orange, PD=Blue", (15, iy_diag ), font, 0.30, (180, 180, 180), 1, cv2.LINE_AA)
                
                # ── 🎨 灰色看板區右欄排版（單欄垂直對齊 ＋ 豐富資訊融合版） ──
                rx_start = max(15, w_raw - 350) # 稍微往左挪一點點(350)，幫長文字爭取水平空間
                iy, ix = 16, rx_start           # 第一行起點 y 稍微往上調(16)，給 4 行垂直排版舒適的間距
                
                # 建立一個安全範圍查表字典，防止 Index 錯位
                nr_dict = dict(zip(self.cli_names, self.normal_range))

                for idx, k in enumerate(self.cli_names):
                    # ── 🎯 頂部過濾線：依據妳前面的要求，如果要順便過濾 PL_Dist 可留著，不需要的話可以拿掉這兩行 ──
                       
                    # 1. 抓取誤差值 (Err)
                    ev = cl_entry.get(f'{k}_Err_dark', np.nan)
                    # 2. 抓取預測值 (PD) - 從前面的 pd_cli_dark 字典撈取
                    pd_val = pd_cli_dark.get(k, np.nan)
                    # 3. 抓取真實答案 (GT) - 從原本的 gd_cli_dark 字典撈取
                    gt_val = gt_cli.get(k, np.nan)

                    # 只要預測值跟真實值都有數值，就進行豐富格式渲染
                    if not np.isnan(pd_val) and not np.isnan(gt_val):
                        unit = "deg" if k != 'PL_Dist' else "px"
                        
                        # 4. 安全獲取該指標的醫學標準正常範圍
                        nr_str = nr_dict.get(k, "None")
                        
                        # 🎯 完美重塑妳指定的字串格式：FMF[PD:幾度, GT:幾度, Err:幾度(範圍)]
                        # 如果 ev 剛好是 nan，就顯示 N/A
                        err_str = f"{ev:.1f}" if not np.isnan(ev) else "N/A"
                        if k=='PL_Dist':
                            text_to_show = f"{k}[PD:{pd_val:.1f}, GT:{gt_val:.1f}, Err:{err_str}{unit}]"
                        else:
                            text_to_show = f"{k}[PD:{pd_val:.1f}, GT:{gt_val:.1f}, Err:{err_str}{unit}({nr_str})]"
                        
                        # 使用粉嫩的淡黃色(150, 255, 255)或淺綠，讓長文字在灰色畫布上清晰易讀
                        cv2.putText(vis_img, text_to_show, (ix, iy), font, ts, (150, 255, 255), 1, cv2.LINE_AA)
                        
                        # ── 🟢 垂直單欄排版核心：不分奇偶數，每一個指標印完直接換行 ──
                        iy += 14  # 每行向下挪 14 像素，4行剛好完美塞在 65px 高度的畫布內

                if is_worst: cv2.imwrite(str(save_path / "worst_cases" / f"worst_Ensemble_{p.stem}.png"), vis_img)
                else: cv2.imwrite(str(save_path / "better_cases" / f"Ensemble_{p.stem}.png"), vis_img)
                
            else:
                # ── 🟢 盲測模式：將預測的角度絕對值實時記錄，準備寫入 Excel 大表 ──
                blind_entry = {
                    'Image_Name': p.name, 
                    'Status': 'Success' if pd_vis.sum() > 0 else 'Failed', 
                    'Disease_Diagnosis': disease_status
                }
                # 注入真實角度數值
                for k in self.cli_names:
                    blind_entry[f'{k}_Predicted_Value'] = pd_cli_dark[k]
                blind_image_summary.append(blind_entry)
                
                # =========================================================================
                # 🎯 終極簡單修正：先在乾淨原圖上劃線，再擴展灰色看板，完美物理遮擋穿透線！
                # =========================================================================
                
                # 1. 建立一個專門用來劃線的臨時原圖拷貝 (此時還沒有灰色看板)
                line_img = img_raw.copy()
                pred_px_dark_global_raw = pred_px_dark + np.array([rx1, ry1])
                
                # 2. 在原圖空間劃線與畫圓圈 (完全不需要帶 offset_y，維持最原始簡單的公式)
                self._draw_clinical_geometry(line_img, pred_px_dark_global_raw, pd_vis, self.color_pd, thickness=1)
                for i in range(8):
                    if pd_vis[i] > 0: 
                        cv2.circle(line_img, (int(round(pred_px_dark_global_raw[i][0])), int(round(pred_px_dark_global_raw[i][1]))), 4, self.color_pd, -1, cv2.LINE_AA)
                
                # 3. 💥 關鍵核心：把劃好線的圖「往上擴展」80像素灰色畫布，直接一刀切齊所有衝上去的線！
                canvas_h = 80
                vis_img = cv2.copyMakeBorder(
                    line_img, 
                    top=canvas_h, bottom=0, left=0, right=0, 
                    borderType=cv2.BORDER_CONSTANT, 
                    value=[45, 45, 45]
                )
                
                # =========================================================================
                
                # ── 🎨 盲測灰色看板區排版（像素級動態折行完全體） ──
                # 左欄：影像基礎資訊
                cv2.putText(vis_img, f"IMG: {p.name}", (15, 18), font, ts, (240, 240, 240), 1, cv2.LINE_AA)
                
                diag_text = f"DIAGNOSIS: {disease_status}"
                diag_color = (100, 100, 255) if "Suspected" in disease_status or "Abnormal" in disease_status or "Potential Anomaly" in disease_status else (100, 255, 100)
                
                # 1. 🔍 動態計算右指標邊界，留出 30px 安全空格緩衝
                rx_start = max(15, w_raw - 220)
                max_allow_width = rx_start - 15 - 30 
                
                # 2. 🧠 盲測專用大字體(0.45) 像素級動態折行演算法
                words = diag_text.split(' ')
                lines = []
                current_line = ""
                
                for word in words:
                    test_line = f"{current_line} {word}".strip()
                    # 使用盲測大字體 0.45 進行精準寬度計算
                    (w_text, h_text), _ = cv2.getTextSize(test_line, font, 0.35, 1)
                    
                    if w_text <= max_allow_width:
                        current_line = test_line
                    else:
                        if current_line: 
                            lines.append(current_line)
                        current_line = word
                if current_line:
                    lines.append(current_line)
                
                # 3. 🎨 自適應 Y 軸字體渲染排版
                if len(lines) == 1:
                    # 只有一行，完美置中 (0.45 大字體)
                    cv2.putText(vis_img, lines[0], (15, 42), font, 0.35, diag_color, 1, cv2.LINE_AA)
                else:
                    # 折成雙行時，微調字體至 0.40 並且動態錯開高度，確保視覺美感
                    iy_diag = 36
                    for line in lines[:3]:  # 安全鎖，限制最高兩行
                        cv2.putText(vis_img, line, (15, iy_diag), font, 0.35, diag_color, 1, cv2.LINE_AA)
                        iy_diag += 14  # 行高間距
                
                # 右欄：印出預測出的絕對臨床角度
                iy, ix = 16, rx_start  # 🌟 起始高度 y 調至 16，與有答案模式完全對齊
                
                for idx, k in enumerate(self.cli_names):
                    val = pd_cli_dark[k]
                    if k == 'PL_Dist':
                        continue
                        
                    if not np.isnan(val):
                        unit = "deg" if k != 'PL_Dist' else "px"
                        
                        # 🎯 完美對齊陣列對照
                        nr_str = self.normal_range[idx]
                        text_to_show = f"{k}: {val:.1f}{unit} ({nr_str})"
                        
                        # 使用高亮淡黃色渲染
                        cv2.putText(vis_img, text_to_show, (ix, iy), font, ts, (255, 255, 150), 1, cv2.LINE_AA)
                        
                        # ── 🟢 垂直單欄排版核心：取消原本的左右挪動，每一個指標印完直接強迫垂直換行！ ──
                        iy += 14  # 每行向下挪 14 像素，完美排開
                
                # 儲存最終完美的盲測預測圖片
                cv2.imwrite(str(save_path / "blind_predictions" / f"Predicted_{p.stem}.png"), vis_img)
                
            # 將所有點逆投影回全圖大座標，傳遞標準清單給 6宮格
            gt_data_for_grid = (gt_px + np.array([rx1, ry1]), gt_vis) if has_ground_truth else None
            pred_px_dark_global = pred_px_dark + np.array([rx1, ry1])
            
            img_raw_enhanced_bgr = cv2.cvtColor(img_enhanced, cv2.COLOR_GRAY2BGR)
            self._plot_ensemble_comparison_grid(
                img_raw = img_raw_enhanced_bgr, 
                fold_data_list = fold_global_coords_list, 
                final_coords = pred_px_dark_global, 
                final_vis = pd_vis, 
                disease_status = disease_status, 
                gt_data = gt_data_for_grid, 
                save_path = save_path / "predict_all" / f"grid_comparison_{p.stem}.png",
                img_enhanced = img_gray 
            )

        # ── 🟢 導出集成 Excel 大表（盲測集同步解鎖各項角度預測欄位！） ──
        report_name = f"Ensemble_5Fold_Academic_Report_V{version}.xlsx" if has_ground_truth else f"Ensemble_5Fold_Clinical_Blind_Report_V{version}.xlsx"
        with pd.ExcelWriter(save_path / report_name, engine='openpyxl') as writer:
            if has_ground_truth: 
                pd.DataFrame(cl_records).to_excel(writer, sheet_name="Clinical_Details_Raw", index=False)
            else: 
                # 💥 盲測模式：此時 blind_image_summary 已包含各 angles 的 Predicted_Value 欄位！
                pd.DataFrame(blind_image_summary).to_excel(writer, sheet_name="Ensemble_Clinical_Outputs", index=False)
            for kpt_name in self.kpt_names: 
                pd.DataFrame(trace_buffers[kpt_name]).to_excel(writer, sheet_name=f"Trace_{kpt_name}", index=False)
        print(f"🎉 Ensemble Process Success! Report saved to {save_path / report_name}")
        
        # 導出與單兵縱向 100% 同步的進階學術指標大表
        if has_ground_truth:
            df_pt_raw = pd.DataFrame(pt_records); df_cl_raw = pd.DataFrame(cl_records)
            advanced  = self.get_advanced_metrics(df_pt_raw, df_cl_raw)
            df_cli_summary = self._append_stats_rows(advanced['df_cli_summary'])
            print(f"System PCK AUC (DARK): {advanced['PCK_AUC_dark']:.4f}")
            pt_stats = []
            for name in self.kpt_names:
                sub = df_pt_raw[df_pt_raw['Point'] == name]; tp = sub[sub['status'] == 'TP']
                tp_count, gt_count, pd_count, m_gt_abs = len(tp), sub['gt_exists'].sum(), (sub['pd_exists'] == True).sum(), (sub['gt_exists'] == False).sum()
                rec = tp_count / gt_count * 100 if gt_count > 0 else 0
                prec = tp_count / pd_count * 100 if pd_count > 0 else 0
                pt_stats.append({'Point': name, 'Detection Rate (%)': pd_count / total_imgs * 100, 'Recall (%)': rec, 'Precision (%)': prec, 'F1-Score (%)': 2*rec*prec/(rec+prec) if (rec+prec) > 0 else 0, 'Missing Rate (%)': (sub['status']=='FN').sum() / gt_count * 100 if gt_count > 0 else 0, 'UDR (%)': (sub['status']=='FP').sum() / m_gt_abs * 100 if m_gt_abs > 0 else 0, 'Point_AUC': advanced['Point_AUCs_dark'].get(name, 0), 'NME_orig': sub['nme'].dropna().mean(), 'NME_dark': sub['nme_dark'].dropna().mean(), 'cMRE (px)': tp['dist'].mean() if tp_count > 0 else np.nan, 'cMRE_dark (px)': tp['dist_dark'].mean() if tp_count > 0 else np.nan, 'Improvement (%)': (tp['dist'].mean() - tp['dist_dark'].mean()) / tp['dist'].mean() * 100 if tp_count > 0 and tp['dist'].mean() > 0 else 0, 'STD (Matched)': tp['dist'].std() if tp_count > 1 else 0.0, 'MAE': sub['dist'].dropna().mean(), 'MSE': sub['mse'].dropna().mean(), 'PCK@0.05 (System) (%)': ((sub['status']=='TP') & (sub['dist'] < sub['d_norm']*self.pck_threshold)).sum() / gt_count * 100 if gt_count > 0 else 0, 'PCK@0.05 (Det-only) (%)': (tp['dist'] < tp['d_norm']*self.pck_threshold).mean() * 100 if tp_count > 0 else 0})
            df_pt_summary  = pd.DataFrame(pt_stats)
            df_mre_detail  = self._append_stats_rows(df_pt_raw.pivot(index='Image', columns='Point', values='dist')[self.kpt_names])
            df_mre_dark    = self._append_stats_rows(df_pt_raw.pivot(index='Image', columns='Point', values='dist_dark')[self.kpt_names])
            df_cl_detail   = self._append_stats_rows(df_cl_raw.set_index('Image'))
            self._plot_summary_recall_mre(df_pt_raw,   save_path / f"{model_type}_Summary_Recall_MRE.png")
            self._plot_detailed_results(df_pt_raw,    save_path / f"{model_type}_Detailed_Distributions.png")
            
            academic_report_name = f"{model_type}_Ensemble_Academic_Report_V{version}.xlsx"
            with pd.ExcelWriter(save_path / academic_report_name) as writer:
                pd.DataFrame([{'Metric': 'System_PCK_AUC_Original', 'Value': advanced['PCK_AUC_orig']}, {'Metric': 'System_PCK_AUC_DARK', 'Value': advanced['PCK_AUC_dark']}, {'Metric': 'Mean_Improvement (%)', 'Value': df_pt_summary['Improvement (%)'].mean()}]).to_excel(writer, sheet_name="Overall_Summary", index=False)
                df_pt_summary.to_excel(writer, sheet_name="Point_Metrics_Summary", index=False)
                df_cli_summary.to_excel(writer, sheet_name="Clinical_Indicators_Summary")
                df_mre_detail.to_excel(writer,  sheet_name="MRE_Per_Image_Orig")
                df_mre_dark.to_excel(writer,    sheet_name="MRE_Per_Image_DARK")
                df_cl_detail.to_excel(writer,   sheet_name="Clinical_Details_Raw")
            print(f"📈 Complete Academic report saved: {save_path / academic_report_name}")
        gc.collect()