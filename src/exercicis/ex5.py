"""Exercici 5: Entrenament de la CNN amb data augmentation i normalització."""

import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
from torchvision import transforms
import config
from exercicis.ex4 import CNN_CIFAR10, comptar_parametres

RUTA_DADES = "./data"
RUTA_MODEL = "model/cnn_cifar10.pth"
BATCH_SIZE = 128
EPOQUES = 15
LR = 0.001


def obtenir_dataloaders(ruta_dades=RUTA_DADES, batch_size=BATCH_SIZE):
    """Prepara els DataLoaders amb data augmentation i normalització CIFAR-10."""
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    trainset = torchvision.datasets.CIFAR10(
        root=ruta_dades, train=True, download=True, transform=transform_train
    )
    testset = torchvision.datasets.CIFAR10(
        root=ruta_dades, train=False, download=True, transform=transform_test
    )

    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, test_loader


def desar_grafiques_entrenament(historial):
    """Desa les gràfiques d'evolució de loss i accuracy a img/."""
    os.makedirs("img", exist_ok=True)
    epoques = range(1, len(historial["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epoques, historial["train_loss"], label="Train Loss")
    ax1.plot(epoques, historial["val_loss"], label="Val Loss")
    ax1.set_title(f"Evolució Loss - {config.NOM_ALUMNE}")
    ax1.set_xlabel("Època")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2.plot(epoques, historial["train_acc"], label="Train Accuracy")
    ax2.plot(epoques, historial["val_acc"], label="Val Accuracy")
    ax2.set_title(f"Evolució Accuracy - {config.NOM_ALUMNE}")
    ax2.set_xlabel("Època")
    ax2.set_ylabel("Accuracy")
    ax2.legend()

    plt.tight_layout()
    ruta_grafica = f"img/grafica_ex5_{config.NOM_ALUMNE}_{config.DATE_TIME}.png"
    plt.savefig(ruta_grafica)
    plt.close(fig)
    print(f"Gràfiques d'entrenament desades a: {ruta_grafica}")


def entrenar_o_carregar_model(ruta_model=RUTA_MODEL, epoques=EPOQUES, batch_size=BATCH_SIZE, lr=LR):
    """Entrena el model CNN o el carrega des de disc si ja existeix."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN_CIFAR10(num_classes=10).to(device)
    train_loader, test_loader = obtenir_dataloaders(batch_size=batch_size)

    print("=== EXERCICI 4 i 5: MODEL CNN I ENTRENAMENT ===")
    print(f"Dispositiu d'execució: {device}")
    print(f"Paràmetres totals del model: {comptar_parametres(model)}")

    # Si el model ja existeix, el carreguem directament
    if os.path.exists(ruta_model):
        model.load_state_dict(torch.load(ruta_model, map_location=device))
        print(f"Model existent carregat des de '{ruta_model}'. S'omet l'entrenament.\n")
        return model, test_loader, device

    criteri = nn.CrossEntropyLoss()
    optimitzador = optim.Adam(model.parameters(), lr=lr)
    historial = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    for epoca in range(1, epoques + 1):
        model.train()
        loss_acumulada = 0.0
        encerts = 0
        total = 0

        for imatges, etiquetes in train_loader:
            imatges = imatges.to(device)
            etiquetes = etiquetes.to(device)

            optimitzador.zero_grad()
            sortides = model(imatges)
            loss = criteri(sortides, etiquetes)
            loss.backward()
            optimitzador.step()

            loss_acumulada += loss.item() * imatges.size(0)
            _, prediccions = torch.max(sortides, 1)
            total += etiquetes.size(0)
            encerts += (prediccions == etiquetes).sum().item()

        train_loss = loss_acumulada / total
        train_acc = encerts / total

        # Validació sobre el conjunt de test
        model.eval()
        val_loss_acum = 0.0
        val_encerts = 0
        val_total = 0

        with torch.no_grad():
            for imatges, etiquetes in test_loader:
                imatges = imatges.to(device)
                etiquetes = etiquetes.to(device)

                sortides = model(imatges)
                loss = criteri(sortides, etiquetes)

                val_loss_acum += loss.item() * imatges.size(0)
                _, prediccions = torch.max(sortides, 1)
                val_total += etiquetes.size(0)
                val_encerts += (prediccions == etiquetes).sum().item()

        val_loss = val_loss_acum / val_total
        val_acc = val_encerts / val_total

        historial["train_loss"].append(train_loss)
        historial["val_loss"].append(val_loss)
        historial["train_acc"].append(train_acc)
        historial["val_acc"].append(val_acc)

        print(
            f"Època [{epoca:02d}/{epoques}] - "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
        )

    carpeta_model = os.path.dirname(ruta_model)
    if carpeta_model:
        os.makedirs(carpeta_model, exist_ok=True)

    torch.save(model.state_dict(), ruta_model)
    print(f"Model desat correctament a: {ruta_model}")
    desar_grafiques_entrenament(historial)
    print()

    return model, test_loader, device
