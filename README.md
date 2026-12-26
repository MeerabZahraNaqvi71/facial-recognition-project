\# Facial Recognition Project

Face recognition on LFW with a Siamese network and triplet loss (PyTorch), served by FastAPI.



\## Folder structure

\- `00`-`04` notebooks: cropping, exploration, triplets, training, mining

\- `src/`: dataset, model, loss

\- `face.py`: detection, embeddings, gallery

\- `test.py`: verification and identification

\- `app.py`: backend; `static/`: web page

\- `saved\_model/`: weights, config, split, threshold



\## How to install

&#x20;   python -m venv .venv

&#x20;   .venv\\Scripts\\activate

&#x20;   pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu



\## How to train

Download LFW into `data/lfw`, then run the notebooks in order: 01, 00\_crop\_faces, 02, 04.



\## How to test

&#x20;   python test.py



\## How to run the app

&#x20;   uvicorn app:app

Open http://127.0.0.1:8000 (the page loads libraries from the internet).



\## Results

Mining, validation triplet accuracy after 3 epochs: easy 0.866, semi-hard 0.861, hard 0.829.



Test results: (paste the lines printed by test.py here)
threshold 0.835 | test accuracy 0.818 | AUC 0.902
known identification accuracy: 0.617
unknown rejected: 0.01

## Limitations
In the app I set the naming threshold by hand to 0.75. My own photos and most gallery test photos were recognised, but David_Beckham showed as Unknown and some strangers were given names. The model was trained from scratch for a short time. More epochs and data augmentation could improve it.
