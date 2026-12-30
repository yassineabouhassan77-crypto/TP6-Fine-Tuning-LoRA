# TP6 — Fine-tuning d'un LLM avec LoRA

Activité pratique N°6, IA Générative (EMSI, Pr Youssfi).

## Objectif

Adapter **Qwen/Qwen2.5-1.5B-Instruct** à une tâche de classification. À partir d'une tâche décrite en texte libre, le modèle doit répondre uniquement avec un objet JSON à trois champs :

| Champ | Valeurs possibles |
|---|---|
| `categorie` | developpement, bug, reunion, redaction, analyse_donnees, administratif, support_client, autre |
| `priorite` | haute, moyenne, basse |
| `bloquant` | true, false |

Exemple : « L'application plante au démarrage sur Android 14 » → `{"categorie": "bug", "priorite": "haute", "bloquant": true}`

L'énoncé nomme le premier champ `category`. Les fichiers de données utilisent `categorie` : c'est ce nom qui est gardé partout.

## Démarche

1. **Étape 1, référence** : évaluer le modèle de base sur `validation.jsonl` (7 exemples).
2. **Étape 2, fine-tuning** : entraîner un adaptateur LoRA sur `train.jsonl` (24 exemples), l'enregistrer, le recharger avec le modèle de base, l'évaluer avec les mêmes critères, comparer, puis fusionner l'adaptateur avec le modèle.

Les deux notebooks utilisent la même fonction `evaluer` de `utils.py`, donc les scores sont comparables.

## Structure

```
├── data/
│   ├── train.jsonl              # 24 exemples d'entraînement
│   └── validation.jsonl         # 7 exemples de validation
├── utils.py                     # predire() et evaluer(), communs aux deux étapes
├── etape1_baseline.ipynb        # étape 1 : évaluation du modèle de base
├── etape2_finetuning_lora.ipynb # étape 2 : LoRA, évaluation, comparaison, fusion
├── results/                     # scores (JSON) et graphiques
├── captures/                    # captures des notebooks exécutés
├── requirements.txt
└── GUIDE_GIT.md
```

`adaptateur/`, `modele_fusionne/` et `checkpoints/` ne sont pas dans le dépôt : ils sont lourds et le notebook de l'étape 2 les recrée.

## Exécution

**Sur Google Colab (GPU T4)**

1. Ouvrir `etape1_baseline.ipynb`, choisir un environnement d'exécution avec GPU, puis exécuter toutes les cellules.
2. Faire de même avec `etape2_finetuning_lora.ipynb`.

La première cellule de code installe les bibliothèques, la suivante télécharge `utils.py` et `data/` depuis ce dépôt. L'étape 2 télécharge aussi `results/baseline.json`, c'est-à-dire la référence présente dans le dépôt, calculée sur RTX 4060.

**En local (GPU NVIDIA)**

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt ipykernel
```

Exécuter ensuite les deux notebooks dans l'ordre. La fusion écrit un modèle de 3,1 Go : prévoir au moins 15 Go libres sur le disque.

Les résultats ci-dessous viennent d'une exécution locale sur une RTX 4060 Laptop (8 Go, bfloat16).

## Configuration LoRA

| Paramètre | Valeur |
|---|---|
| `r` / `lora_alpha` / `lora_dropout` | 16 / 32 / 0.05 |
| `target_modules` | `all-linear` |
| Paramètres entraînés | 18,5 M sur 1 562 M, soit **1,18 %** |
| Epochs / batch effectif / learning rate | 5 / 8 / 2e-4 |
| Taille de l'adaptateur | 74 Mo |

## Résultats

| Critère | Modèle de base | Base + LoRA | Écart |
|---|---:|---:|---:|
| JSON valide | 100 % | 100 % | 0 pt |
| Catégorie | 57 % | **100 %** | +43 pts |
| Priorité | 29 % | **57 %** | +29 pts |
| Bloquant | **100 %** | 71 % | −29 pts |
| Tout correct | 14 % | **57 %** | +43 pts |

![Scores avant et après fine-tuning](results/comparaison.png)

### Courbe de loss

![Loss d'entraînement et de validation](results/courbe_loss.png)

La loss de validation descend de 0,115 à 0,038 à l'epoch 3, puis remonte légèrement (0,048 à l'epoch 5) : c'est un début de surapprentissage. Avec `load_best_model_at_end=True`, c'est le modèle de l'epoch 3 qui est gardé.

### Interprétation

- **Le fine-tuning aide nettement.** Le modèle donne 4 réponses entièrement justes sur 7, contre 1 sur 7 avant. Toutes les catégories sont correctes.
- **Le format est mieux respecté.** Le JSON était déjà valide avant, mais le modèle de base ajoutait souvent un champ `description` non demandé. Il a disparu après le fine-tuning.
- **`bloquant` a régressé : 2 erreurs, contre 0 avant.** Le plantage Android est prédit non bloquant et la demande de remboursement est prédite bloquante. Une cause possible est le manque d'exemples : 4 tâches bloquantes seulement sur les 24 de `train.jsonl`.
- **La priorité reste difficile** : 3 erreurs sur 7. Elle dépend davantage du jugement que des mots de la phrase.

### Fusion de l'adaptateur

`merge_and_unload()` ajoute l'adaptateur aux poids du modèle de base : W' = W + (α/r)·B·A. Le modèle fusionné (3,1 Go) se recharge ensuite sans `peft`.

Rechargé et évalué, il donne la même réponse que base + LoRA sur **6 exemples sur 7** :

| Critère | Base + LoRA | Modèle fusionné |
|---|---:|---:|
| JSON valide | 100 % | 100 % |
| Catégorie | 100 % | 86 % |
| Priorité | 57 % | 57 % |
| Bloquant | 71 % | 71 % |
| Tout correct | 57 % | 43 % |

La réponse qui change est « Quel est le meilleur restaurant près de la gare ? » : `autre` devient `reunion`. La fusion est correcte, l'écart vient de l'arrondi des poids en bfloat16. Le modèle adapté hésitait déjà entre les deux catégories (45 % contre 40 %), et l'arrondi les met à égalité (41 % chacune).

Sur trois nouvelles descriptions, absentes des données, le modèle fusionné produit un JSON valide avec une catégorie cohérente :

| Tâche | Réponse |
|---|---|
| Le site affiche une page blanche pour tous les utilisateurs depuis une heure | bug, moyenne, bloquant |
| Préparer l'ordre du jour de la réunion budget de mardi | reunion, moyenne, non bloquant |
| Ajouter un mode sombre dans l'application, quand on aura le temps | developpement, moyenne, non bloquant |

La priorité est `moyenne` dans les trois cas, alors qu'on attendrait plutôt `haute` pour la première et `basse` pour la dernière : c'est bien le point faible du modèle.

### Limites

Avec 7 exemples de validation, une seule réponse change un score de 14 points. De plus, ces mêmes exemples servent à choisir le meilleur epoch. Ces scores montrent donc une tendance, pas une mesure précise. Pour aller plus loin, il faudrait plus de données, surtout des tâches bloquantes, et un jeu de test séparé.

## Captures

| Étape | Capture |
|---|---|
| 1.2 Évaluation du modèle de base | [1_evaluation_base.png](captures/1_evaluation_base.png) |
| 2.2 Entraînement | [2_entrainement.png](captures/2_entrainement.png) |
| 2.4 Évaluation du modèle adapté | [3_evaluation_lora.png](captures/3_evaluation_lora.png) |
| 2.4 Comparaison | [4_comparaison.png](captures/4_comparaison.png) |
| 2.5 Fusion | [5_fusion.png](captures/5_fusion.png) |
