"""Exercici 3: Visualització de 5 imatges aleatòries per classe."""

import random
import matplotlib.pyplot as plt
import config

MOSTRES_PER_CLASSE = 5
LLAVOR = 42

def visualitzar_mostres(trainset, mostres_per_classe=MOSTRES_PER_CLASSE, llavor=LLAVOR):
    """Genera i desa una quadrícula 10x5 amb imatges aleatòries de cada classe."""
    random.seed(llavor)
    num_classes = len(config.CLASSES)

    # Agrupem els índexs de cada classe
    indexs_per_classe = {i: [] for i in range(num_classes)}
    for idx, etiqueta in enumerate(trainset.targets):
        indexs_per_classe[etiqueta].append(idx)

    fig, axes = plt.subplots(num_classes, mostres_per_classe, figsize=(8, 14))
    fig.suptitle(f"Mostres CIFAR-10 (10x5) - {config.NOM_ALUMNE}", fontsize=12)

    for classe_idx in range(num_classes):
        seleccionats = random.sample(indexs_per_classe[classe_idx], mostres_per_classe)
        for col, img_idx in enumerate(seleccionats):
            img_tensor, _ = trainset[img_idx]
            # Passem de (C, H, W) a (H, W, C) per dibuixar amb matplotlib
            img_np = img_tensor.permute(1, 2, 0).numpy()
            ax = axes[classe_idx, col]
            ax.imshow(img_np)
            ax.axis("off")
            if col == 0:
                ax.set_title(config.CLASSES[classe_idx], loc="left", fontsize=9)

    plt.tight_layout()
    ruta_grafica = f"img/grafica_ex3_{config.NOM_ALUMNE}_{config.DATE_TIME}.png"
    plt.savefig(ruta_grafica)
    plt.close(fig)

    print("=== EXERCICI 3: VISUALITZACIÓ 10x5 ===")
    print(f"Quadrícula desada a: {ruta_grafica}\n")
    return ruta_grafica
