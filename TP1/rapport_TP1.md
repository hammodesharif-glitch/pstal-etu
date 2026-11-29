# TP1 - Étiquetage morpho-syntaxique (POS) avec un réseau récurrent

PSTAL, Master IAAA, Aix-Marseille Université<br>
Mohammad Al Sharif

## 1. Objectif

Le but est de prédire l'étiquette UPOS (colonne 4 du format CoNLL-U) de chaque mot d'une phrase, à partir de la forme du mot seulement (colonne FORM). C'est une tâche d'étiquetage de séquences : une phrase de n mots donne n étiquettes.

## 2. Données

Corpus Sequoia, version simplifiée (`sequoia-ud.parseme.frsemcor.simple`), découpage fourni.

| Partie | Phrases | Mots | Mots OOV |
|--------|--------:|-----:|---------:|
| train  | 2 184   | -    | -        |
| dev    | 402     | 9 702 | 884 (9,1 %) |
| test   | 447     | 9 598 | 912 (9,5 %) |

Un mot est OOV s'il n'apparaît pas dans le train. Le vocabulaire des mots construit sur le train contient 8 289 entrées (dont `<PAD>` et `<UNK>`), et celui des étiquettes 17 entrées (16 étiquettes UPOS + `<PAD>`).

## 3. Méthode

### 3.1 Préparation des données

Les mots et les étiquettes sont convertis en entiers avec `CoNLLUReader` (`to_int_and_vocab` pour le train, `to_int_from_vocab` pour le dev). On réserve l'indice 0 pour `<PAD>` dans les deux vocabulaires et l'indice 1 pour `<UNK>` dans le vocabulaire des mots. Les mots du dev absents du train reçoivent l'indice de `<UNK>`.

Pour former des batches, les phrases sont tronquées ou complétées par des 0 jusqu'à une longueur L = 100. Nous n'avons pas gardé L = 40 (valeur du code `textclassif`) car 294 phrases du train dépassent 40 mots, alors que seulement 5 dépassent 100.

### 3.2 Modèle

Le modèle (`model.py`) reprend `GRUClassifier` du code `textclassif`, partagé entre les scripts d'entraînement et de prédiction :

- `nn.Embedding` (|Vw| x 100, `padding_idx=0`)
- `nn.GRU` unidirectionnel (100 -> 100, `batch_first=True`, `bias=False`)
- `nn.Dropout(0.1)`
- `nn.Linear` (100 -> 17)

La seule modification par rapport à la classification de textes est la sortie du GRU : on utilise tous les états cachés (`gru(x)[0]`, de taille B x L x 100) au lieu du dernier état (`gru(x)[1]`). On obtient ainsi un vecteur de scores par mot, de taille B x L x 17. Le modèle a 890 617 paramètres, dont 828 900 pour les embeddings.

### 3.3 Entraînement

- Perte : `CrossEntropyLoss(ignore_index=0)`, pour ne pas compter les positions de padding. Les scores sont transposés en B x 17 x L avant le calcul de la perte.
- Optimiseur : Adam (taux d'apprentissage par défaut, 0,001), batches de 32 phrases, 5 epochs.
- À chaque epoch, la fonction `perf` calcule la perte et l'exactitude sur le dev. L'exactitude est calculée uniquement sur les vrais mots grâce au masque `y != 0`.
- Le fichier `.pt` sauvegardé contient les poids, les deux vocabulaires et les hyper-paramètres (`d_embed`, `d_hidden`).

### 3.4 Prédiction

La prédiction se fait phrase par phrase, sans troncature ni padding. Le score de l'étiquette `<PAD>` est mis à moins l'infini avant l'argmax : sans cela, le modèle prédisait `<PAD>` pour quelques mots réels (4 mots du dev dans un essai). Les indices sont reconvertis en étiquettes avec `Util.rev_vocab` et la sortie est écrite au format CoNLL-U. L'évaluation utilise `lib/evaluate.py`.

## 4. Résultats

Courbe d'apprentissage (perte moyenne par batch, exactitude sur le dev) :

| Epoch | Perte train | Perte dev | Exactitude dev |
|------:|------------:|----------:|---------------:|
| 1 | 1,869 | 1,160 | 68,09 % |
| 2 | 0,984 | 0,793 | 76,68 % |
| 3 | 0,741 | 0,642 | 81,27 % |
| 4 | 0,603 | 0,548 | 84,22 % |
| 5 | 0,502 | 0,483 | 86,10 % |

Résultats avec `lib/evaluate.py` (exactitude UPOS) :

| Corpus | Tous les mots | Mots OOV |
|--------|--------------:|---------:|
| dev  | 86,09 % (8 352 / 9 702) | 58,14 % (514 / 884) |
| test | 85,54 % (8 210 / 9 598) | 55,81 % (509 / 912) |

L'exactitude calculée par `perf` en fin d'entraînement (86,10 %) correspond à celle de `evaluate.py` sur le dev (86,09 %, l'écart vient de l'arrondi), ce qui confirme que le masquage du padding est correct.

## 5. Analyse

- **Pas de surapprentissage visible.** Les pertes train et dev baissent encore à l'epoch 5 et l'exactitude dev augmente à chaque epoch. Le modèle n'a donc pas convergé ; plus d'epochs donneraient probablement un meilleur score. Nous n'avons fait aucun réglage des hyper-paramètres : les valeurs utilisées sont des valeurs par défaut.
- **Les mots OOV sont la principale source d'erreurs.** Ils représentent environ 9 % des mots mais leur exactitude est de 56-58 %, contre environ 89 % pour les mots connus. Pour le modèle, tous les mots inconnus ont la même représentation (`<UNK>`) ; il ne peut s'appuyer que sur le contexte gauche. Une représentation à base de caractères permettrait d'utiliser la forme du mot (majuscule, suffixe).
- **Contexte limité.** Le GRU est unidirectionnel : la décision pour un mot ne dépend que des mots précédents. Un GRU bidirectionnel utiliserait aussi le contexte droit.
- **Variabilité.** Aucune graine aléatoire n'est fixée, donc les résultats changent un peu d'une exécution à l'autre (un autre entraînement avec les mêmes paramètres a donné 85,35 % sur le dev).

## 6. Utilisation

Depuis la racine du dépôt :

```
python TP1/train_postag.py \
    sequoia/sequoia-ud.parseme.frsemcor.simple.train \
    sequoia/sequoia-ud.parseme.frsemcor.simple.dev \
    --model TP1/model.pt

python TP1/predict_postag.py TP1/model.pt \
    sequoia/sequoia-ud.parseme.frsemcor.simple.test \
    TP1/test.pred

python lib/evaluate.py -p TP1/test.pred \
    -g sequoia/sequoia-ud.parseme.frsemcor.simple.test \
    -t sequoia/sequoia-ud.parseme.frsemcor.simple.train
```

Options de `train_postag.py` : `--epochs`, `--d-embed`, `--d-hidden`, `--max-len`, `--model`.
