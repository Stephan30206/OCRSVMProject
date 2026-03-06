#!/usr/bin/env python3
"""
Script pour télécharger le dataset MNIST (fichiers binaires)
Utilise plusieurs sources alternatives si une échoue
"""

import os
import urllib.request
import gzip
import shutil

# Sources alternatives pour MNIST
SOURCES = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://github.com/czifan/MNIST-dataset/raw/master/",
    "http://yann.lecun.com/exdb/mnist/"
]

# Liste des fichiers à télécharger
FILES = {
    "train-images-idx3-ubyte.gz": "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte.gz": "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte.gz": "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte.gz": "t10k-labels-idx1-ubyte"
}

# Créer le répertoire de destination
DATA_DIR = "data/mnist"
os.makedirs(DATA_DIR, exist_ok=True)

print(f"📁 Répertoire de destination: {DATA_DIR}")
print(f"🔄 Téléchargement du dataset MNIST...\n")

for gz_file, output_file in FILES.items():
    output_path = os.path.join(DATA_DIR, output_file)
    
    # Vérifier si le fichier existe déjà
    if os.path.exists(output_path):
        print(f"✅ {output_file} existe déjà")
        continue
    
    downloaded = False
    for source_url in SOURCES:
        url = source_url + gz_file
        gz_path = os.path.join(DATA_DIR, gz_file)
        
        try:
            print(f"⬇️  Tentative de téléchargement {gz_file} depuis {source_url}...", end=" ")
            urllib.request.urlretrieve(url, gz_path)
            print("✅")
            
            print(f"📦 Décompression {gz_file}...", end=" ")
            with gzip.open(gz_path, 'rb') as f_in:
                with open(output_path, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            print("✅")
            
            # Supprimer le fichier .gz
            os.remove(gz_path)
            downloaded = True
            break
            
        except Exception as e:
            print(f"Échec")
            # Continuer avec la prochaine source
            continue
    
    if not downloaded:
        print(f"❌ Impossible de télécharger {gz_file} depuis toutes les sources")
        exit(1)

print("\n✅ Tous les fichiers MNIST ont été téléchargés avec succès!")
print(f"\n📂 Fichiers présents dans {DATA_DIR}:")
for file in os.listdir(DATA_DIR):
    file_path = os.path.join(DATA_DIR, file)
    if os.path.isfile(file_path):
        size_mb = os.path.getsize(file_path) / (1024 * 1024)
        print(f"  - {file} ({size_mb:.1f} MB)")
