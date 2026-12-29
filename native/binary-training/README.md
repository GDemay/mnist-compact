# Refaire l’entraînement

Lancer depuis la racine du dossier décompressé, avec les données MNIST vérifiées par le script de test.

```sh
python3 native/binary-training/train.py data/mnist.npz --width 28
```

Sans `--width`, le script ajuste toutes les largeurs indiquées dans `RUNS`. La largeur 28 écrit ses 628 octets dans `refit/q281.bin`. La dernière valeur du nom indique le nombre de bits par poids caché. Les fichiers contiennent les poids, les gains et les biais. Les calculs flottants peuvent varier d’une machine à l’autre.

## Données

Le code lit seulement les tableaux d’entraînement. Les 50 000 premières images servent à ajuster les coefficients. Les 10 000 dernières servent à choisir les variantes avant le test. Aucune image de test MNIST ou de QMNIST n’intervient dans ces deux étapes.

Pour chaque chiffre, la grille de 4 × 4 mesure quatre directions de contour, les zones fermées et la densité d’encre. Les transformations d’entraînement incluent de petites translations et des variations d’échelle, de courbure et d’inclinaison. Le nombre de vues déformées par image passe de six à douze. Chaque époque garde en moyenne un quart d’images intactes.

## Optimisations

- Le taux de neurones désactivés pendant l’entraînement diminue au fil des dernières époques.
- Dès le premier tiers de l’entraînement passé, le réseau utilise les codes entiers pour la prédiction. Il ajuste encore les coefficients flottants et les rapproche progressivement de ces codes pour stabiliser les dernières étapes.
- Pour les configurations à distillation, un réseau de 64 neurones entraîné sur le même sous-ensemble fournit des scores qui complètent les étiquettes. Ce réseau sert uniquement à l’entraînement.
- La sélection compare les erreurs et la perte logarithmique sur les images de validation, puis sur quatre déformations supplémentaires de chaque image. Les scores finaux proviennent d’un seul modèle par largeur, après arrondi des paramètres flottants.

La configuration et l’époque retenues sont fixes dans `train.py` pour reproduire les fichiers sans répéter la recherche. Le fichier `teacher.py` définit le réseau d’apprentissage auxiliaire et prépare les descripteurs des images.

## Format

Chaque couche enregistre ses neurones à la suite. Un neurone caché utilise 96 codes d’un bit, puis son gain et son biais en virgule flottante 16 bits, petit-boutiste. Un neurone de sortie utilise un code de quatre bits par neurone caché, puis ses deux valeurs flottantes au même format. Les bits de poids faible viennent en premier. Le code entier c représente 2c − 1 dans la couche cachée et 2c − 15 en sortie.

Avec H neurones cachés, il y a 108H + 20 valeurs apprises et 21H + 40 octets de données. Le code d’inférence se compte séparément.

## Lecture de la validation

Le tableau `selection.tsv` rapporte un modèle retenu par largeur. Par exemple, le nom `s28_7_108` signifie une largeur de 28, la configuration 7 et un arrêt à l’époque 108. Les indices supérieurs ou égaux à 8 réutilisent les mêmes configurations avec une autre graine. Les quatre déformations de validation restent séparées du test officiel.

Pour chaque essai, la présélection garde les cinq plus petits scores E + 2 200 L. E est le nombre d’erreurs sur les 10 000 images de validation et L est la perte logarithmique moyenne. Après arrondi, la sélection finale minimise 0,45 E + 0,05 D + 800 L + 320 V. D et V sont le nombre d’erreurs et la perte moyenne sur les 40 000 déformations de validation. Ces coefficients servent à la sélection des modèles. Ils n’interviennent pas dans les prédictions.
