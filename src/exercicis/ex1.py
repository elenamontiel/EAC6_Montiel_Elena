"""Exercici 1: Càrrega del dataset CIFAR-10 sense normalitzar."""

import torchvision
from torchvision import transforms

RUTA_DADES = "./data"

def carregar_dataset_basic(ruta_dades):
    """Descarrega i carrega els conjunts d'entrenament i test de CIFAR-10 sense normalitzar."""
    transform_basic = transforms.Compose([transforms.ToTensor()])

    # Descarreguem els conjunts de train i test
    trainset = torchvision.datasets.CIFAR10(
        root=ruta_dades, train=True, download=True, transform=transform_basic
    )
    testset = torchvision.datasets.CIFAR10(
        root=ruta_dades, train=False, download=True, transform=transform_basic
    )

    # Mostrem per pantalla les respostes demanades a l'enunciat
    print("=== EXERCICI 1: CÀRREGA DEL DATASET ===")
    print(f"Imatges d'entrenament: {len(trainset)}")
    print(f"Imatges de test: {len(testset)}")

    imatge_mostra, _ = trainset[0]
    print(f"Mida de cada imatge (canals, alçada, amplada): {tuple(imatge_mostra.shape)}\n")

    return trainset, testset
