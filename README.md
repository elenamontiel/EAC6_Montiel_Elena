
# EAC6 - Classificació d'imatges CIFAR-10 amb PyTorch - (Ex. 11)
**Autora:** Elena Montiel  
**Assignatura:** 5073 - Programació en Intel·ligència Artificial (U5 - Gestió de projectes d'intel·ligència artificial)

## Estructura del projecte

```text
EAC6_Montiel_Elena
|-- LICENSE
|-- README.md
|-- captures
|   |-- Montiel_Sanchez_Elena_Captura_Fitxers.png
|   |-- Montiel_Sanchez_Elena_Captura_Pylint.png
|   |-- Montiel_Sanchez_Elena_Captura_Pylint_2.png
|   |-- Montiel_Sanchez_Elena_Captura_Pylint_3.png
|   |-- Montiel_Sanchez_Elena_Captura_Pylint_4.png
|   |-- Montiel_Sanchez_Elena_Captura_Resultats.png
|   |-- Montiel_Sanchez_Elena_Captura_Resultats_ex1.png
|   |-- Montiel_Sanchez_Elena_Captura_Resultats_ex2.png
|   |-- Montiel_Sanchez_Elena_Captura_Resultats_ex3.png
|   |-- Montiel_Sanchez_Elena_Captura_Resultats_ex4_i_5.png
|   |-- Montiel_Sanchez_Elena_Captura_Resultats_ex6.png
|   `-- Montiel_Sanchez_Elena_Captura_Tests.png
|-- data
|   |-- cifar-10-batches-py
|   |   |-- batches.meta
|   |   |-- data_batch_1
|   |   |-- data_batch_2
|   |   |-- data_batch_3
|   |   |-- data_batch_4
|   |   |-- data_batch_5
|   |   |-- readme.html
|   |   `-- test_batch
|   `-- cifar-10-python.tar.gz
|-- doc
|   |-- config.html
|   |-- exercicis.ex1.html
|   |-- exercicis.ex2.html
|   |-- exercicis.ex3.html
|   |-- exercicis.ex4.html
|   |-- exercicis.ex5.html
|   |-- exercicis.ex6.html
|   |-- exercicis.html
|   `-- main.html
|-- img
|   |-- grafica_ex2_Elena_Montiel_20261213_184317.png
|   |-- grafica_ex3_Elena_Montiel_20261213_184317.png
|   |-- grafica_ex5_Elena_Montiel_20261213_184317.png
|   `-- grafica_ex6_Elena_Montiel_20261213_184317.png
|-- model
|   `-- cnn_cifar10.pth
|-- requirements.txt
|-- src
|   |-- __init__.py
|   |-- config.py
|   |-- exercicis
|   |   |-- __init__.py
|   |   |-- ex1.py
|   |   |-- ex2.py
|   |   |-- ex3.py
|   |   |-- ex4.py
|   |   |-- ex5.py
|   |   `-- ex6.py
|   `-- main.py
`-- tests
    |-- __init__.py
    `-- tests_ex4.py
```

## Instal·lació en un entorn venv net

Des de l'arrel del projecte (EAC6_Montiel_Elena), crea un entorn virtual nou, activa'l i instal·la les dependències indicades a requirements.txt:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
(A Windows PowerShell, per activar l'entorn virtual es fa servir .\.venv\Scripts\Activate.ps1.)


## Execució del projecte

Un cop activat l'entorn virtual i amb les dependències instal·lades, executa el programa principal des de l'arrel del projecte (EAC6_Montiel_Elena):

```bash
PYTHONPATH=src python3 src/main.py
```

Si ja existeix el model entrenat dins de model/, l'execució pot carregar-lo directament per fer les prediccions sobre el conjunt de test; per tornar a entrenar des de zero, cal esborrar el fitxer del model guardat a model/.

## Fitxers requirements.txt i LICENSE

- requirements.txt: llista les llibreries necessàries per executar el projecte, els tests i l'anàlisi estàtica (com torch, torchvision, matplotlib, scikit-learn, pytest i pylint).

- LICENSE: conté els termes de llicència del codi del projecte (per exemple, llicència MIT).



## Anàlisi estàtica de codi — Pylint (Ex. 8)

Per comprovar la qualitat i l'estil del codi font s'utilitza **Pylint**. 

### Com executar la comprovació

Des de l'arrel del projecte (EAC6_Montiel_Elena), amb l'entorn virtual activat i les dependències instal·lades, executeu:

```bash
PYTHONPATH=src pylint src/
```

## Generació de la documentació — pydoc (Ex. 9)

La documentació dels mòduls i funcions es genera amb pydoc i es desa dins de la carpeta doc/.

### Com generar la documentació
Des de l'arrel del projecte (EAC6_Montiel_Elena), executeu:

```bash
cd doc && PYTHONPATH=../src python -m pydoc -w config main exercicis exercicis.ex1 exercicis.ex2 exercicis.ex3 exercicis.ex4 exercicis.ex5 exercicis.ex6 && cd ..
```

## Execució dels tests - (Ex. 10)

Per comprovar el funcionament correcte d’alguna de les funcions definides en els exercicis.

### Com executar la comprovació

Des de l'arrel del projecte (EAC6_Montiel_Elena), amb l'entorn virtual activat i les dependències instal·lades, executeu:

```bash
PYTHONPATH=src pytest tests/tests_ex4.py
```


## Comandes per pujar el projecte a GitHub

Des de l'arrel del projecte (EAC6_Montiel_Elena), un cop creat el repositori buit a GitHub, pots pujar els fitxers amb aquestes comandes:

```bash
git init
git add .
git commit -m "Versió final EAC6 CIFAR-10 CNN"
git branch -M main
git remote add origin [https://github.com/USUARI/EAC6_Montiel_Elena.git](https://github.com/USUARI/EAC6_Montiel_Elena.git)
git push -u origin main
```

(Substitueix USUARI pel teu nom d'usuari de GitHub i assegura't de tenir un .gitignore adequat perquè no es pugin fitxers pesants o temporals innecessaris.)


## Referències

- PyTorch: https://pytorch.org/docs/stable/index.html
  - DataLoader: https://docs.pytorch.org/docs/2.15/data.html
  - Saving and Loading Models: https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html
- Torchvision i CIFAR-10:
  - Torchvision: https://pytorch.org/vision/stable/index.html
  - Dataset CIFAR-10: https://www.cs.toronto.edu/~kriz/cifar.html
- Scikit-learn: https://scikit-learn.org/stable/
  - Classification report i confusion matrix: https://scikit-learn.org/stable/modules/model_evaluation.html
- NumPy: https://numpy.org/doc/stable/index.html
- Matplotlib: https://matplotlib.org/stable/plot_types/index.html
- Pylint: https://pylint.readthedocs.io/
  - pydoc: https://docs.python.org/3/library/pydoc.html
  - pytest: https://docs.pytest.org/
- GitHub: https://docs.github.com/
- Material del curs: Apunts i enunciats de la Unitat 5 (5073 - Programació en Intel·ligència Artificial) de l'IOC.
- Suport d'IA: Eines d'intel·ligència artificial generativa utilitzades com a suport per a l'organització del projecte, la revisió d'estil del codi i la redacció de la documentació.
