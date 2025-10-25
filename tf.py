#importando as bibliotecas
from ultralytics import YOLO
import os
import cv2
import pandas as pd
import imagehash
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import opendatasets as od
import numpy as np


#carregando o modelo pré-treinado YOLOv8 para segmentação
model = YOLO('yolov8n-seg.pt')

#função para segmentar carros em uma imagem usando YOLOv8
def segment_cars_yolo(image_path):
    image = cv2.imread(image_path)
    h, w = image.shape[:2]
    results = model(image_path)
    final_mask = np.zeros((h, w), dtype=np.uint8)
    for result in results:
        mask = result.masks.data.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy()
        for i, cls in enumerate(class_ids):
            if int(cls) != 2:                              
                continue
            single_mask = mask[i]                     
            if single_mask.shape != (h, w):
                mask_resized = cv2.resize(single_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            else:
                mask_resized = single_mask

            mask_binary = (mask_resized > 0.5).astype(np.uint8) * 255
            final_mask = np.maximum(final_mask, mask_binary)

    return final_mask

#função para aplicar a máscara de forma segura
def apply_mask_safely(image, mask):
    if image.shape[:2] != mask.shape:
        mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    else:
        mask_resized = mask

    masked_image = cv2.bitwise_and(image, image, mask=mask_resized)
    return masked_image



def plot_results(image_folder, results_folder, batch_size=4, save_folder='comparacao_resultados'):
    image_files = sorted([f for f in os.listdir(image_folder) if f.endswith(('.jpg', '.png', '.jpeg'))])
    result_files = sorted([f for f in os.listdir(results_folder) if f.startswith('carro_segmentado_')])
    
    # Processa em batches de 4
    for i in range(0, len(image_files), batch_size):
        batch_imgs = image_files[i:i + batch_size]
        
        # Cria figura com 4 linhas e 2 colunas
        fig, axes = plt.subplots(min(batch_size, len(batch_imgs)), 2, figsize=(12, 4*min(batch_size, len(batch_imgs))))
        if len(batch_imgs) == 1:
            axes = axes.reshape(1, -1)
            
        fig.suptitle(f'Batch {i//batch_size + 1}', fontsize=16)
        
        # Para cada imagem no batch
        for j, img_file in enumerate(batch_imgs):
            # Carrega imagem original
            img_path = os.path.join(image_folder, img_file)
            original = cv2.imread(img_path)
            original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
            
            # Carrega resultado
            result_file = f'carro_segmentado_{img_file}'
            result_path = os.path.join(results_folder, result_file)
            if os.path.exists(result_path):
                result = cv2.imread(result_path)
                result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
            else:
                print(f"Resultado não encontrado para {img_file}")
                result_rgb = np.zeros_like(original_rgb)
            
            # Plota original
            axes[j, 0].imshow(original_rgb)
            axes[j, 0].set_title(f'Original: {img_file}')
            axes[j, 0].axis('off')
            
            # Plota resultado
            axes[j, 1].imshow(result_rgb)
            axes[j, 1].set_title(f'Segmentação')
            axes[j, 1].axis('off')
        
        plt.tight_layout()
        save_path = os.path.join(save_folder, f'comparacao_batch_{i//batch_size + 1}.png')
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"Saved comparison to {save_path}")
        plt.show()





def main():

    N = len(os.listdir(datasets_path))

    
    img_files = os.listdir(datasets_path)[:N]

    for i in range(N):
            img_path = os.path.join(datasets_path, img_files[i])
    
            image = cv2.imread(img_path)
            #segmentação
            mask = segment_cars_yolo(img_path)
            cv2.imwrite(f"{output_mask_path}/carro_mask_{img_files[i]}", mask)
            
            #aplicando a máscara de forma segura
            result = apply_mask_safely(image, mask)
            cv2.imwrite(f"{output_path}/carro_segmentado_{img_files[i]}", result)
    #plot_results(datasets_path, output_path, batch_size=4, save_folder=comparison_dir)

if __name__ == "__main__":
    #baixando o dataset
    od.download("https://www.kaggle.com/datasets/trainingdatapro/car-masks/code")
    
    #definindo o caminho do dataset
    datasets_path = 'car-masks/cars/img/'
    masks_path = 'car-masks/cars/masks/'
    output_path = 'car-masks/cars/results'
    output_mask_path = 'car-masks/cars/masks-results'
    comparison_dir = 'car-masks/cars/comparacao_resultados'
    os.makedirs(output_path, exist_ok=True)
    os.makedirs(output_mask_path, exist_ok=True)
    os.makedirs(comparison_dir, exist_ok=True)

    main()