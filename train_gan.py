import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from gan_extension.generator_wrapper import SinSRGenerator
from gan_extension.discriminator import PatchDiscriminator

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from pathlib import Path
from basicsr.utils import imread, img2tensor, tensor2img
from gan_extension.generator_wrapper import SinSRGenerator
from gan_extension.discriminator import PatchDiscriminator


# --- Dataset ---
class SRDataset(Dataset):
    def __init__(self, lr_dir, hr_dir):
        self.lr_paths = sorted(Path(lr_dir).glob("*"))
        self.hr_paths = sorted(Path(hr_dir).glob("*"))
        assert len(self.lr_paths) == len(self.hr_paths), "LR/HR folder mismatch"

    def __len__(self): return len(self.lr_paths)

    def __getitem__(self, idx):
        lr_img = imread(str(self.lr_paths[idx]), chn='rgb', dtype='float32')
        hr_img = imread(str(self.hr_paths[idx]), chn='rgb', dtype='float32')
        lr_tensor = img2tensor(lr_img)  # [C,H,W], [0,1]
        hr_tensor = img2tensor(hr_img)
        return lr_tensor, hr_tensor


# --- Training ---
def train_gan(lr_dir, hr_dir, epochs=50, batch_size=4, lr=1e-4, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    G = SinSRGenerator().to(device)
    D = PatchDiscriminator().to(device)

    opt_G = optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_D = optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

    criterion_adv = nn.BCEWithLogitsLoss()
    criterion_l1 = nn.L1Loss()

    dataset = SRDataset(lr_dir, hr_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    for epoch in range(epochs):
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")
        for lr_img, hr_img in pbar:
            lr_img, hr_img = lr_img.to(device), hr_img.to(device)

            # --- Generator forward ---
            sr_img = G(lr_img)

            # --- Train Discriminator ---
            pred_real = D(hr_img)
            pred_fake = D(sr_img.detach())

            loss_D_real = criterion_adv(pred_real, torch.ones_like(pred_real))
            loss_D_fake = criterion_adv(pred_fake, torch.zeros_like(pred_fake))
            loss_D = 0.5 * (loss_D_real + loss_D_fake)

            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

            # --- Train Generator ---
            pred_fake_for_G = D(sr_img)
            adv_loss = criterion_adv(pred_fake_for_G, torch.ones_like(pred_fake_for_G))
            l1_loss = criterion_l1(sr_img, hr_img)
            loss_G = l1_loss + 1e-3 * adv_loss

            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()

            pbar.set_postfix({"L_D": loss_D.item(), "L_G": loss_G.item()})

        # save checkpoints
        torch.save(G.state_dict(), f"weights/SinSR_GAN_G_epoch{epoch+1}.pth")
        torch.save(D.state_dict(), f"weights/SinSR_GAN_D_epoch{epoch+1}.pth")
        

if __name__ == "__main__":
    train_gan("datasets/LR", "datasets/HR")
