"""Exercici 2: Anàlisi exploratòria de dades (EDA) de CIFAR-10."""

import matplotlib.pyplot as plt
import config

def analisi_exploratoria(trainset):
    """Compta les imatges per classe i genera un diagrama de barres."""
    recompte = {classe: 0 for classe in config.CLASSES}

    # Comptem quantes imatges pertanyen a cada etiqueta
    for etiqueta in trainset.targets:
        nom_classe = config.CLASSES[etiqueta]
        recompte[nom_classe] += 1

    print("=== EXERCICI 2: EDA (DISTRIBUCIÓ DE CLASSES) ===")
    for classe, total in recompte.items():
        print(f"  - {classe}: {total} imatges")
    print("Les classes estan perfectament balancejades (5.000 per classe).\n")

    # Generem i desem el diagrama de barres amb el nom i timestamp
    plt.figure(figsize=(10, 5))
    plt.bar(list(recompte.keys()), list(recompte.values()), color="#2b6cb0")
    plt.title(f"Distribució de classes CIFAR-10 - {config.NOM_ALUMNE}")
    plt.xlabel("Classe")
    plt.ylabel("Nombre d'imatges")
    plt.xticks(rotation=30)
    plt.tight_layout()

    ruta_grafica = f"img/grafica_ex2_{config.NOM_ALUMNE}_{config.DATE_TIME}.png"
    plt.savefig(ruta_grafica)
    plt.close()
    print(f"Gràfica desada a: {ruta_grafica}\n")
    return recompte
