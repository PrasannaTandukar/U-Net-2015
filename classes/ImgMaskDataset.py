import os, glob, random
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

class ImgMaskDataset(Dataset):
    def __init__(self, images_dir, masks_dir, size=256, augment=True):
        self.images = sorted(glob.glob(os.path.join(images_dir, "*")))
        self.masks = sorted(glob.glob(os.path.join(masks_dir, "*")))
        assert len(self.images) == len(self.masks), "Images and masks count mismatch"
        self.size = size
        self.augment = augment

    def __len__(self):
        return len(self.images)
    
    def _load_pair(self, idx):
        img = Image.open(self.images[idx]).convert("RGB")
        msk = Image.open(self.masks[idx]).convert("L")
        return img, msk
    
    def __getitem__(self, idx):
        img, msk = self._load_pair(idx)

        # Resize the images
        img = TF.resize(img, (self.size, self.size), interpolation=Image.BILINEAR)
        msk = TF.resize(msk, (self.size, self.size), interpolation=Image.NEAREST)

        # Augmentation of the image
        if self.augment:
            if random.random() < 0.5:
                img = TF.hflip(img)
                msk = TF.hflip(msk)
            if random.random() < 0.5:
                img = TF.vflip(img)
                msk = TF.vflip(msk)
            if random.random() < 0.5:
                angle = random.choice([0, 90, 180, 270])
                img = TF.rotate(img, angle)
                msk = TF.rotate(msk, angle)
        
        img = TF.to_tensor(img)
        msk = torch.from_numpy((np.array(msk) > 0).astype(np.float32))
        msk = msk.unsqueeze(0)

        return img, msk
