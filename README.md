# MNIST compact · version 2

[**Try the live demo →**](https://mnist-compact-gdemay.langoouste.chatgpt.site)

Draw a digit on your phone or computer. Both models run locally in your browser. No installation or sign-in required.

**nn24fast** améliore la précision sur les deux jeux, réduit le nombre de paramètres et ramène le temps médian de traitement de 63,0 à 40,4 µs par image sur la machine de test. **bin28** conserve le même nombre de paramètres que le modèle autonome précédent, mais réduit le fichier de 363 octets. **bin26** occupe 42 octets de moins que bin28 et reste au-dessus de 99 % sur les deux jeux. **nn60** fait le moins d’erreurs sur MNIST. **nn62** arrive en tête sur QMNIST.

Pour dessiner, ouvrir `dessin-mnist-v2.html` dans un navigateur. Les deux réseaux bin26 et nn60 partagent le calcul des caractéristiques. La page conserve les exemples et les modèles sur l’appareil. Les 10 000 prédictions de chaque modèle JavaScript correspondent à celles de son exécutable. Les tests de dessin ont couvert la souris et une simulation tactile sous Chromium. La page entière occupe 20 147 octets, interface et exemples inclus, contre 28 198 précédemment.

## Exécutables autonomes

Les tailles sont en octets. Chaque programme Linux x86-64-v3 embarque ses propres poids, le code de prédiction, les constantes, les en-têtes ELF et les entrées/sorties. Il n’utilise aucune bibliothèque d’inférence. Le fichier `model.bin` contient une copie des poids pour reconstruire le programme.

| Dossier dans native/ | Total | Poids | Paramètres | MNIST | QMNIST extra |
|---|---:|---:|---:|---:|---:|
| previous | 1 899 | 964 | 3 044 | 99,17 % | 99,086 % |
| bin26 | 1 494 | 586 | 2 828 | 99,28 % | 99,042 % |
| bin28 | 1 536 | 628 | 3 044 | 99,25 % | 99,100 % |
| nn18 | 1 542 | 634 | 1 964 | 99,07 % | 99,032 % |
| nn20 | 1 608 | 700 | 2 180 | 99,28 % | 99,066 % |
| nn22 | 1 674 | 766 | 2 396 | 99,17 % | 99,126 % |
| bin36 | 1 704 | 796 | 3 908 | 99,20 % | 99,154 % |
| nn24 | 1 740 | 832 | 2 612 | 99,29 % | 99,164 % |
| nn56 | 2 796 | 1 888 | 6 068 | 99,34 % | 99,332 % |
| nn60 | 2 928 | 2 020 | 6 500 | 99,46 % | 99,302 % |
| nn62 | 2 994 | 2 086 | 6 716 | 99,42 % | 99,342 % |

Le code et les en-têtes passent de 935 à 908 octets. Les changements portent sur l’ordre des données, l’usage des registres, le calcul du poids signé et la boucle de remplissage des zones fermées. Le calcul utilise les mêmes caractéristiques géométriques pour chaque chiffre. Aucune règle propre à un chiffre n’a été ajoutée.

Les modèles **bin** ont des poids cachés à 1 bit. Les modèles **nn** utilisent 2 bits. La couche de sortie utilise 4 bits. Chaque neurone conserve un gain et un biais de 16 bits chacun. Pour H neurones cachés, il y a 108H + 20 paramètres, soit 21H + 40 octets dans le premier cas et 33H + 40 dans le second. Le nombre de paramètres et la taille des données n’évoluent donc pas toujours ensemble.

Par rapport à previous, **bin26** réduit les poids de 39,2 % et le programme de 21,3 %. Il corrige 11 erreurs nettes sur MNIST, avec 22 erreurs supplémentaires sur les 50 000 images de QMNIST. **bin28** corrige 8 et 7 erreurs nettes respectivement. **nn24** a 432 paramètres de moins et corrige 12 et 39 erreurs nettes.

Le meilleur modèle de précision de la version précédente pesait 3 087 octets. Il faisait 57 erreurs sur MNIST et 343 sur QMNIST. **nn60** fait 54 et 349 erreurs. **nn62** en fait 58 et 329. Ces petits écarts sont des observations sur les jeux utilisés.

## Temps de calcul

Sur cinq passages, les versions les plus petites bin26 et nn24 ont pris respectivement 10,9 % et 12,5 % de temps en plus par image que previous. Le journal est dans `native/timing.txt`. Deux variantes rapides ont donc été ajoutées. Elles sautent le traitement des pixels sans encre, sans remplissage et sans voisin actif. Leurs boucles limitent aussi les lectures de mémoire qui se chevauchent.

| Variante | Total | Code et en-têtes | Poids | Paramètres | MNIST | QMNIST extra |
|---|---:|---:|---:|---:|---:|---:|
| bin26fast | 1 519 | 933 | 586 | 2 828 | 99,28 % | 99,042 % |
| nn24fast | 1 765 | 933 | 832 | 2 612 | 99,29 % | 99,164 % |

Chaque nouvelle comparaison alterne l’ordre d’exécution des programmes sur les 10 000 images MNIST. Après un passage de chauffe exclu du calcul, la médiane porte sur sept passages, lecture et écriture comprises.

| Comparaison | previous | Variante rapide | Temps gagné |
|---|---:|---:|---:|
| bin26fast | 71,879 µs | 46,617 µs | 35,15 % |
| nn24fast | 63,004 µs | 40,430 µs | 35,83 % |

Les temps varient avec la charge de la machine. Comparer les deux valeurs d’une même ligne. Les journaux complets sont dans chaque `results.txt`.

## Python compressé

Les modèles de ce dossier dérivent de [Philleo-993 de Joe Philleo](https://github.com/jphilleo/mnist-golf-1000), sous licence MIT. Le fichier original de 993 octets et sa licence sont inclus. Cette catégorie compte le fichier Python gzip complet, poids et prédiction inclus. Python, PyTorch, l’ouverture du gzip et le banc de test restent externes.

| Fichier dans torch/ sans .py.gz | Total | Valeurs entières | Décodeur gzip seul | MNIST | QMNIST extra |
|---|---:|---:|---:|---:|---:|
| Ancien micro786 | 786 | 976 | 304 | 99,12 % | 98,892 % |
| Ancien retain958 | 958 | 986 | 317 | 99,25 % | 99,080 % |
| nano | 761 | 976 | 286 | 99,12 % | 98,892 % |
| tiny | 765 | 976 | 280 | 99,12 % | — |
| mini | 772 | 916 | 286 | 99,10 % | — |
| lite | 781 | 916 | 289 | 99,19 % | 98,942 % |
| prune | 787 | 916 | 286 | 99,19 % | 98,942 % |
| sharp | 805 | 976 | 280 | 98,99 % | — |
| slim | 812 | 916 | 294 | 99,12 % | 98,904 % |
| speed | 844 | 976 | 286 | 99,09 % | — |
| focus | 849 | 976 | 290 | 99,22 % | 99,014 % |
| detail | 891 | 976 | 289 | 99,23 % | — |
| edge | 940 | 986 | 302 | 99,24 % | — |
| anchor | 950 | 937 | 307 | 99,25 % | 99,080 % |

Un tiret indique un test non effectué. Le décodeur seul est mesuré en retirant le contenu de la chaîne de poids, puis en recompressant le code restant avec Zopfli et 15 itérations. Il inclut les constantes hors tableau. Ce code isolé ne peut pas classer une image. Le total est mesuré directement, car les tailles gzip séparées ne s’additionnent pas.

- **anchor** conserve les scores de retain958 avec 49 valeurs de moins. Soustraire le score de la dernière classe à toutes les classes laisse leur classement intact en arithmétique exacte. Il suffit de stocker neuf lignes et de compléter par un zéro.
- **focus** utilise 16 translations au lieu de 25. **speed** en utilise 9. **lite** supprime six entrées de chacun des dix scores de sortie, puis réajuste les poids sur les données d’entraînement. **nano** conserve la structure de micro786. Les versions lite et nano réordonnent les données pour mieux les compresser.
- Les variantes et les scores sous le seuil sont conservés pour permettre la comparaison. Les fichiers `torch/sizes.txt` et `torch/replay.txt` décrivent le décompte et la reconstruction.

## Reproduire les résultats

MNIST couvre les 10 000 images de test. L’évaluation supplémentaire utilise les indices 10 000 à 59 999 de [QMNIST](https://github.com/facebookresearch/qmnist), avec la première colonne des étiquettes. Les 10 000 premières images de QMNIST qui recouvrent MNIST sont exclues. Les réglages des nouveaux modèles utilisent le jeu d’entraînement MNIST. Plusieurs candidats ont été comparés sur le test public. Ces résultats ne prouvent pas un record mondial et ne prédisent pas la précision sur un dessin personnel.

Les commandes suivantes partent du dossier extrait sous Linux, avec Python 3.12 et les outils GNU as, ld et strip prenant en charge `--strip-section-headers`. Pour entraîner les modèles natifs, installer aussi g++ avec C++17. Le test télécharge les images dans `data/` si nécessaire et vérifie leur empreinte SHA-256.

```sh
python3 -m pip install numpy==2.3.5 scipy==1.17.0 torch==2.8.0 zopfli==0.4.3
sh native/previous/build.sh
sh native/bin26/build.sh
sh native/bin28/build.sh
sh native/nn60/build.sh
sh native/nn24fast/build.sh
python3 native/check.py --new native/nn24fast/digits --qmnist --rounds 7
python3 native/check.py --new native/bin26/digits --qmnist
python3 native/check.py --new native/bin28/digits --qmnist
python3 native/check.py --new native/nn60/digits --qmnist
(cd torch && sha256sum -c SHA256SUMS)
python3 torch/evaluate.py anchor.py.gz
python3 torch/evaluate.py anchor.py.gz --extra
python3 torch/evaluate.py lite.py.gz
python3 torch/shard.py lite.py.gz --jobs 3
python3 torch/rebuild.py
```

Le programme `digits` lit des images de 784 octets sur son entrée standard, ligne par ligne, fond à zéro et encre à 255. Il écrit un chiffre ASCII puis un saut de ligne par image. Les fichiers `results.txt` consignent les contrôles du flux, la reconstruction, la permutation des poids du 2 et du 7 et le cas de dix sorties identiques.

### Entraînement et recalibrage

```sh
python3 native/binary-training/train.py data/mnist.npz --width 26
cmp refit/q261.bin native/bin26/model.bin
python3 native/training/train.py data/mnist.npz --width 60
cmp refit/q602.bin native/nn60/model.bin
python3 torch/rebuild.py data/mnist.npz
```

Les variantes natives utilisent une grille de 4 × 4 avec six mesures par cellule. L’entraînement emploie douze déformations par image au lieu de six, un taux décroissant de neurones désactivés et, selon la configuration, les scores d’un modèle auxiliaire utilisé uniquement pendant l’entraînement. Les deux dossiers d’entraînement décrivent les réglages et la sélection.

Les variantes PyTorch utilisent les poids publics de départ. Le recalibrage s’appuie sur les 50 000 premières images d’entraînement et sur les sorties du modèle de départ. L’optimisation des poids entiers privilégie les écarts de score qui influent sur les probabilités des classes. Les calculs flottants peuvent varier selon la machine et la version des bibliothèques.

Aucun modèle vérifié ici ne combine 99 % avec 10 ou 14 octets de poids.
