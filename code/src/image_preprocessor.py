import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import shutil
import os

class FetalImageProcessor:
    def __init__(self, params):
        """
        params: 
        example：{
            'use_bilateral': True, 'bilateral_d': 7, 'bilateral_sc': 80, 'bilateral_ss': 90,
            'use_adsharpen': False, 'ads_n_iter': 15, 'ads_kappa': 40, 'ads_strength': 1.2,
            'use_clahe': True, 'clahe_clip': 1.0, 'clahe_tile': 8
        }
        """
        self.params = params

    def apply_bilateral(self, img):
        return cv2.bilateralFilter(
            img, 
            self.params['bilateral_d'], 
            self.params['bilateral_sc'], 
            self.params['bilateral_ss']
        )

    def apply_ad_sharpen(self, img):
        n_iter = self.params['ads_n_iter']
        kappa = self.params['ads_kappa']
        strength = self.params['ads_strength']
        
        img_float = img.astype(np.float32)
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
        sharpened = diffused + detail * strength
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def apply_clahe(self, img):
        clahe = cv2.createCLAHE(
            clipLimit=self.params['clahe_clip'],
            tileGridSize=(self.params['clahe_tile'], self.params['clahe_tile'])
        )
        return clahe.apply(img)

    def process_image(self, img):
        result = img.copy()
        if self.params.get('use_bilateral'):
            result = self.apply_bilateral(result)
        if self.params.get('use_adsharpen'):
            result = self.apply_ad_sharpen(result)
        if self.params.get('use_clahe'):
            result = self.apply_clahe(result)
        return result

def run_batch_processing(input_dir, output_dir, params):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    processor = FetalImageProcessor(params)
    
    # Supports png, jpg, jpeg
    img_files = [f for f in input_path.rglob('*') if f.suffix.lower() in ['.png', '.jpg', '.jpeg']]
    
    print(f"find {len(img_files)} images，starting processing...")
    for img_file in tqdm(img_files):
        # Read grayscale image
        img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
        if img is None: continue

        processed_img = processor.process_image(img)

        # output the processed image to the corresponding path
        rel_path = img_file.relative_to(input_path)
        final_out_path = output_path / rel_path
        final_out_path.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(final_out_path), processed_img)
