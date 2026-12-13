"""Tests unitaris per a l'arquitectura CNN_CIFAR10 de l'exercici 4."""

import sys
import os
import unittest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from exercicis.ex4 import CNN_CIFAR10, comptar_parametres


class TestCNNCifar10(unittest.TestCase):
    """Comprova les dimensions de sortida i el nombre de paràmetres del model."""

    def test_forma_sortida_i_parametres(self) -> None:
        """Verifica que un lot de 4 imatges 3x32x32 retorna forma (4, 10) i 620.810 paràmetres."""
        model = CNN_CIFAR10(num_classes=10)
        entrada = torch.randn(4, 3, 32, 32)
        sortida = model(entrada)

        self.assertEqual(sortida.shape, (4, 10))
        self.assertEqual(comptar_parametres(model), 620810)


if __name__ == "__main__":
    unittest.main()
