"""
This part is based on the dataset class implemented by pytorch, 
including train_dataset and test_dataset, as well as data augmentation
"""
from torch.utils.data import Dataset
import torch
import numpy as np
import random
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms.functional import normalize

#----------------------data augment-------------------------------------------

class RandomCrop:
    def __init__(self, slices):
        self.slices =  slices

    def __call__(self, img, mask):
        random_1 = random.randint(0, img.size(1) - self.slices//8)
        random_2 = random.randint(0, img.size(2) - self.slices)
        random_3 = random.randint(0, img.size(3) - self.slices)

        img = img[:,random_1:random_1+self.slices//8,random_2:random_2+self.slices,
              random_3:random_3+self.slices]
        mask = mask[:, random_1:random_1 + self.slices//8, random_2:random_2 + self.slices,
              random_3:random_3 + self.slices]

        return img, mask

class RandomFlip_LR:
    def __init__(self, prob=0.5):
        self.prob = prob

    def _flip(self, img, prob):
        if prob[0] <= self.prob:
            img = img.flip(2)
        return img

    def __call__(self, img, mask):
        prob = (random.uniform(0, 1), random.uniform(0, 1))
        return self._flip(img, prob), self._flip(mask, prob)

class RandomFlip_UD:
    def __init__(self, prob=0.5):
        self.prob = prob

    def _flip(self, img, prob):
        if prob[1] <= self.prob:
            img = img.flip(3)
        return img

    def __call__(self, img, mask):
        prob = (random.uniform(0, 1), random.uniform(0, 1))
        return self._flip(img, prob), self._flip(mask, prob)

class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img, mask):
        for t in self.transforms:
            img, mask = t(img, mask)
        return img, mask