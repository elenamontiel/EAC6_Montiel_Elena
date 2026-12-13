"""Exercici 6: Avaluació del model sobre el conjunt de test."""

import os
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
import torch
import config

def avaluar_model(model, test_loader, device):
    """Calcula prediccions, imprimeix el classification_report i desa la matriu de confusió."""
    model.eval()
    etiquetes_reals = []
    prediccions_totals = []

    with torch.no_grad():
        for imatges, etiquetes in test_loader:
            imatges = imatges.to(device)
            sortides = model(imatges)
            _, preds = torch.max(sortides, 1)

            etiquetes_reals.extend(etiquetes.cpu().numpy().tolist())
            prediccions_totals.extend(preds.cpu().numpy().tolist())

    print("=== EXERCICI 6: CLASSIFICATION REPORT ===")
    informe = classification_report(
        etiquetes_reals, prediccions_totals, target_names=list(config.CLASSES)
    )
    print(informe)

    # Generem i desem la matriu de confusió
    os.makedirs("img", exist_ok=True)
    matriu = confusion_matrix(etiquetes_reals, prediccions_totals)
    fig, ax = plt.subplots(figsize=(9, 8))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=matriu, display_labels=list(config.CLASSES)
    )
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)
    plt.title(f"Matriu de Confusió CIFAR-10 - {config.NOM_ALUMNE}")
    plt.tight_layout()

    ruta_grafica = f"img/grafica_ex6_{config.NOM_ALUMNE}_{config.DATE_TIME}.png"
    plt.savefig(ruta_grafica)
    plt.close(fig)

    print(f"Matriu de confusió desada a: {ruta_grafica}\n")
    return informe
