import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.amp import autocast, GradScaler

# SAM Kütüphaneleri
from segment_anything import sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide
from dataset import MedSAMDataset

# ==========================================
# 1. KONFİGÜRASYON VE HİPERPARAMETRELER
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_TYPE = "vit_b"

# --- Dosya Yolları ---
CHECKPOINT_PATH = "/content/drive/MyDrive/medsam_project/checkpoints/sam_vit_b_01ec64.pth" 
DATA_DIR = "/content/FLARE22_Preprocessed"             
SPLIT_JSON = "/content/drive/MyDrive/medsam_project/split_metadata.json"                   
SAVE_PATH = "/content/drive/MyDrive/medsam_project/checkpoints/best_medsam_decoder.pth"
RESUME_PATH = "/content/drive/MyDrive/medsam_project/checkpoints/last_sam_checkpoint.pth"

BATCH_SIZE = 2  
EPOCHS = 10
LEARNING_RATE = 1e-4

print(f"--- Çalışan Cihaz: {DEVICE.upper()} ---")

# ==========================================
# 2. YARDIMCI FONKSİYONLAR
# ==========================================
class DiceBCELoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(DiceBCELoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, inputs, targets, smooth=1e-5):
        bce_loss = self.bce(inputs, targets)
        inputs = torch.sigmoid(inputs).view(-1)
        targets = targets.view(-1)
        intersection = (inputs * targets).sum()
        dice_loss = 1 - ((2. * intersection + smooth) / (inputs.sum() + targets.sum() + smooth))
        return 0.5 * bce_loss + 0.5 * dice_loss

def calculate_dice_score(preds, targets, smooth=1e-5):
    preds = torch.sigmoid(preds) > 0.5
    preds = preds.view(-1)
    targets = targets.view(-1)
    intersection = (preds * targets).sum()
    return (2. * intersection + smooth) / (preds.sum() + targets.sum() + smooth)

# ==========================================
# 3. VERİ YÜKLEYİCİLER
# ==========================================
with open(SPLIT_JSON, 'r') as f:
    splits = json.load(f)

train_dataset = MedSAMDataset(DATA_DIR, splits['train'])
val_dataset = MedSAMDataset(DATA_DIR, splits['val'])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ==========================================
# 4. MODEL KURULUMU
# ==========================================
sam_model = sam_model_registry[MODEL_TYPE](checkpoint=CHECKPOINT_PATH).to(DEVICE)
resize_transform = ResizeLongestSide(sam_model.image_encoder.img_size)

for param in sam_model.image_encoder.parameters():
    param.requires_grad = False
for param in sam_model.prompt_encoder.parameters():
    param.requires_grad = False

optimizer = optim.AdamW(sam_model.mask_decoder.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
criterion = DiceBCELoss()
scaler = GradScaler('cuda')

# ==========================================
# 5. YARIM KALAN EĞİTİMİ DEVAM ETTİRME (BATCH LEVEL RESUME)
# ==========================================
START_EPOCH = 0
START_BATCH = 0
best_val_dice = 0.0

if os.path.exists(RESUME_PATH):
    print(f"\n[BİLGİ] Klasörde yarım kalmış eğitim bulundu! {RESUME_PATH} yükleniyor...")
    checkpoint = torch.load(RESUME_PATH, map_location=DEVICE)
    sam_model.mask_decoder.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scaler.load_state_dict(checkpoint['scaler_state_dict'])
    
    START_EPOCH = checkpoint['epoch']
    START_BATCH = checkpoint.get('batch_idx', -1) + 1  # Kalınan batch'in bir sonrakinden başla
    best_val_dice = checkpoint['best_val_dice']
    
    # Eğer o epoch'taki tüm batchler bittiyse sonraki epoch'a geç
    if START_BATCH >= len(train_loader):
        START_EPOCH += 1
        START_BATCH = 0
        
    print(f"--> Eğitime Epoch {START_EPOCH+1}, Batch {START_BATCH} üzerinden devam edilecek. (En İyi Val Dice: {best_val_dice:.4f})")
else:
    print("\n[BİLGİ] Önceki kayıt bulunamadı, eğitime sıfırdan başlanıyor.")

# ==========================================
# 6. EĞİTİM VE DOĞRULAMA DÖNGÜSÜ
# ==========================================
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

for epoch in range(START_EPOCH, EPOCHS):
    sam_model.train()
    train_loss = 0.0
    processed_batches = 0
    
    print(f"\n--- Epoch {epoch+1}/{EPOCHS} Başlıyor ---")
    pbar_train = tqdm(train_loader, desc="Eğitim")
    
    for batch_idx, batch in enumerate(pbar_train):
        # Mid-epoch resume: Eğer yarım kalan epoch'taysak, daha önce işlenmiş batchleri atla
        if epoch == START_EPOCH and batch_idx < START_BATCH:
            continue

        imgs = batch["image"].to(DEVICE)
        masks = batch["mask"].to(DEVICE)
        bboxes = batch["bbox"].unsqueeze(1).to(DEVICE) 

        # DÜZELTME: Orijinal boyutları al ve bboxes tensörünü SAM için transform et
        orig_H = batch["original_size"][0][0].item()
        orig_W = batch["original_size"][1][0].item()
        transformed_bboxes = resize_transform.apply_boxes_torch(bboxes, (orig_H, orig_W))

        optimizer.zero_grad()

        with torch.no_grad():
            input_images = resize_transform.apply_image_torch(imgs.float())
            h, w = input_images.shape[-2:]
            padh = sam_model.image_encoder.img_size - h
            padw = sam_model.image_encoder.img_size - w
            input_images = F.pad(input_images, (0, padw, 0, padh))
            input_images = (input_images - sam_model.pixel_mean) / sam_model.pixel_std
            
            image_embeddings = sam_model.image_encoder(input_images)
            
            # DÜZELTME: transformed_bboxes kullanıyoruz!
            sparse_embeddings, dense_embeddings = sam_model.prompt_encoder(
                points=None, boxes=transformed_bboxes, masks=None
            )

        low_res_masks_list = []
        with autocast('cuda'):
            for i in range(imgs.size(0)):
                low_res_mask, _ = sam_model.mask_decoder(
                    image_embeddings=image_embeddings[i].unsqueeze(0),
                    image_pe=sam_model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings[i].unsqueeze(0),
                    dense_prompt_embeddings=dense_embeddings[i].unsqueeze(0),
                    multimask_output=False,
                )
                low_res_masks_list.append(low_res_mask)
            
            low_res_masks = torch.cat(low_res_masks_list, dim=0)

            if low_res_masks.shape[-2:] != masks.shape[-2:]:
                masks_resized = F.interpolate(masks.float(), size=low_res_masks.shape[-2:], mode="nearest")
            else:
                masks_resized = masks

            loss = criterion(low_res_masks, masks_resized)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        train_loss += loss.item()
        processed_batches += 1
        pbar_train.set_postfix(Loss=f"{loss.item():.4f}")

        # --- DÜZELTME: HER BATCH SONUNDA GÜVENLİ KAYIT ---
        torch.save({
            'epoch': epoch,
            'batch_idx': batch_idx,
            'model_state_dict': sam_model.mask_decoder.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'best_val_dice': best_val_dice
        }, RESUME_PATH)

    avg_train_loss = train_loss / processed_batches if processed_batches > 0 else 0.0
    
    # --- DOĞRULAMA (VALIDATION) ADIMI ---
    sam_model.eval()
    val_loss = 0.0
    val_dice = 0.0
    
    pbar_val = tqdm(val_loader, desc="Doğrulama")
    with torch.no_grad():
        for batch in pbar_val:
            imgs = batch["image"].to(DEVICE)
            masks = batch["mask"].to(DEVICE)
            bboxes = batch["bbox"].unsqueeze(1).to(DEVICE)

            # Doğrulama aşamasında da bbox transformation yapılmalı
            orig_H = batch["original_size"][0][0].item()
            orig_W = batch["original_size"][1][0].item()
            transformed_bboxes = resize_transform.apply_boxes_torch(bboxes, (orig_H, orig_W))

            input_images = resize_transform.apply_image_torch(imgs.float())
            h, w = input_images.shape[-2:]
            padh = sam_model.image_encoder.img_size - h
            padw = sam_model.image_encoder.img_size - w
            input_images = F.pad(input_images, (0, padw, 0, padh))
            input_images = (input_images - sam_model.pixel_mean) / sam_model.pixel_std
            
            image_embeddings = sam_model.image_encoder(input_images)
            
            # Doğrulamada da düzeltilmiş bbox!
            sparse_embeddings, dense_embeddings = sam_model.prompt_encoder(
                points=None, boxes=transformed_bboxes, masks=None
            )
            
            low_res_masks_list = []
            with autocast('cuda'):
                for i in range(imgs.size(0)):
                    low_res_mask, _ = sam_model.mask_decoder(
                        image_embeddings=image_embeddings[i].unsqueeze(0),
                        image_pe=sam_model.prompt_encoder.get_dense_pe(),
                        sparse_prompt_embeddings=sparse_embeddings[i].unsqueeze(0),
                        dense_prompt_embeddings=dense_embeddings[i].unsqueeze(0),
                        multimask_output=False,
                    )
                    low_res_masks_list.append(low_res_mask)
                    
                low_res_masks = torch.cat(low_res_masks_list, dim=0)

                if low_res_masks.shape[-2:] != masks.shape[-2:]:
                    masks_resized = F.interpolate(masks.float(), size=low_res_masks.shape[-2:], mode="nearest")
                else:
                    masks_resized = masks

                v_loss = criterion(low_res_masks, masks_resized)
                val_loss += v_loss.item()
                
                v_dice = calculate_dice_score(low_res_masks, masks_resized)
                val_dice += v_dice.item()

    avg_val_loss = val_loss / len(val_loader)
    avg_val_dice = val_dice / len(val_loader)
    
    print(f"Epoch {epoch+1} Özet | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Dice: {avg_val_dice:.4f}")

    # Sadece başarı artarsa "En İyi Modeli" kaydet
    if avg_val_dice > best_val_dice:
        best_val_dice = avg_val_dice
        torch.save(sam_model.mask_decoder.state_dict(), SAVE_PATH)
        print(f"--> [REKOR] Yeni en iyi model kaydedildi! (Val Dice: {best_val_dice:.4f})")

print("\nEğitim süreci tamamlandı.")
