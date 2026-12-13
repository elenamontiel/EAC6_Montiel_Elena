"""Punt d'entrada principal de l'EAC6: Classificació d'imatges CIFAR-10."""

from exercicis.ex1 import carregar_dataset_basic
from exercicis.ex2 import analisi_exploratoria
from exercicis.ex3 import visualitzar_mostres
from exercicis.ex5 import entrenar_o_carregar_model
from exercicis.ex6 import avaluar_model


def main() -> None:
    """Executa seqüencialment tots els exercicis de l'EAC6."""
    # Ex 1: Càrrega del dataset
    trainset, _ = carregar_dataset_basic(ruta_dades="./data")

    # Ex 2: EDA i diagrama de barres
    analisi_exploratoria(trainset)

    # Ex 3: Visualització 10x5
    visualitzar_mostres(trainset)

    # Ex 4 i Ex 5: Definició de la CNN i entrenament (o càrrega si ja existeix)
    model, test_loader, device = entrenar_o_carregar_model(
        ruta_model="model/cnn_cifar10.pth", epoques=15, batch_size=128, lr=0.001
    )

    # Ex 6: Prediccions, informe de classificació i matriu de confusió
    avaluar_model(model, test_loader, device)


if __name__ == "__main__":
    main()
