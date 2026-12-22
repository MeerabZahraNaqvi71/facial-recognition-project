import os, random
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

DATA_DIR = "data/lfw_cropped"

def build_index(people):
    index = {}
    for p in people:
        folder = os.path.join(DATA_DIR, p)
        index[p] = [os.path.join(folder, fn) for fn in os.listdir(folder)]
    return index

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

class TripletDataset(Dataset):
    def __init__(self, people, transform):
        self.index = build_index(people)
        self.people = list(self.index.keys())
        self.transform = transform
        self.items = [(p, path) for p, paths in self.index.items() for path in paths]
        self.person_to_id = {p: i for i, p in enumerate(self.people)}   # person name -> number

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        person, anchor_path = self.items[idx]
        positive_path = random.choice([x for x in self.index[person] if x != anchor_path])
        neg_person = random.choice(self.people)
        while neg_person == person:
            neg_person = random.choice(self.people)
        negative_path = random.choice(self.index[neg_person])
        a = self.transform(Image.open(anchor_path).convert("RGB"))
        p = self.transform(Image.open(positive_path).convert("RGB"))
        n = self.transform(Image.open(negative_path).convert("RGB"))
        return a, p, n, self.person_to_id[person], self.person_to_id[neg_person]
