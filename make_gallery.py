"""Copy 5 LFW people the model never trained on into my_gallery."""
import json, os, random, shutil

random.seed(1)
split = json.load(open("saved_model/split.json"))
unseen = split["test"] + split["unknown"]
good = [p for p in unseen if len(os.listdir(os.path.join("data/lfw", p))) >= 12]

os.makedirs("test_photos", exist_ok=True)
for person in random.sample(good, 5):
    folder = os.path.join("data/lfw", person)
    files = sorted(os.listdir(folder))
    os.makedirs(os.path.join("my_gallery", person), exist_ok=True)
    for name in files[:10]:                      # 10 photos for the gallery
        shutil.copy(os.path.join(folder, name), os.path.join("my_gallery", person, name))
    for name in files[10:12]:                    # 2 new photos for testing
        shutil.copy(os.path.join(folder, name), "test_photos")
    print(person)