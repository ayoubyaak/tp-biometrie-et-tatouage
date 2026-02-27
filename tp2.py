# ==========================================================
# TP02 : Reconnaissance Empreinte - SSIM (CODE CORRIGÉ)
# ==========================================================

import os
import numpy as np
import matplotlib.pyplot as plt

from skimage.metrics import structural_similarity as compare_ssim
from PIL import Image, ImageFilter, ImageOps


# ==========================================================
# FONCTION PREPROCESS
# ==========================================================
def preprocess(image_path):

    # Vérifier existence image
    if not os.path.exists(image_path):
        print("Erreur : fichier introuvable ->", image_path)
        exit()

    # Charger image
    img = Image.open(image_path)

    # niveaux de gris
    img = img.convert("L")

    # resize
    img = img.resize((300, 300))

    # equalisation histogramme
    img = ImageOps.equalize(img)

    # binarisation
    threshold = 128
    img = img.point(lambda x: 255 if x > threshold else 0)

    # extraction contours
    img = img.filter(ImageFilter.FIND_EDGES)

    return np.array(img)


# ==========================================================
# CALCUL SSIM
# ==========================================================
def calculate_ssim(img1, img2):

    score = compare_ssim(img1, img2, data_range=255)

    return score


# ==========================================================
# DECISION
# ==========================================================
def decision(score, threshold=0.75):

    if score >= threshold:
        return "ACCEPTEE"
    else:
        return "REJETEE"


# ==========================================================
# MAIN
# ==========================================================
if __name__ == "__main__":

    print("Dossier actuel :", os.getcwd())

    # ⚠️ ضع هنا path الصحيح متاع images
    image1_path = r"C:\Users\yaako\Desktop\tp reconisance\empreinte1.png"
    image2_path = r"C:\Users\yaako\Desktop\tp reconisance\empreinte2.png"

    # preprocess
    img1 = preprocess(image1_path)
    img2 = preprocess(image2_path)

    # calcul
    score = calculate_ssim(img1, img2)

    # decision
    result = decision(score)

    print("\nScore SSIM =", score)
    print("Résultat =", result)

    # affichage
    plt.subplot(1,2,1)
    plt.imshow(img1, cmap='gray')
    plt.title("Empreinte 1")
    plt.axis("off")

    plt.subplot(1,2,2)
    plt.imshow(img2, cmap='gray')
    plt.title("Empreinte 2")
    plt.axis("off")

    plt.show()