# TP6 — Fine-tuning d'un LLM avec LoRA

**Yassine Abouhassan**

Activité pratique N°6, IA Générative (EMSI, Pr Youssfi)

On adapte **Qwen2.5-1.5B-Instruct** à une tâche de classification avec LoRA. Sur 7 exemples de validation, le modèle passe de **1 à 4 réponses entièrement correctes**, en entraînant seulement 1,18 % des paramètres.

## Sommaire

1. [Objectif](#1-objectif)
2. [Démarche](#2-démarche)
3. [Résultats](#3-résultats)
4. [Interprétation](#4-interprétation)
5. [Limites](#5-limites)
6. [Exécution](#6-exécution)
7. [Structure du dépôt](#7-structure-du-dépôt)
8. [Captures](#8-captures)

## 1. Objectif

À partir d'une tâche décrite en texte libre, le modèle doit répondre uniquement avec un objet JSON à trois champs :

| Champ | Valeurs possibles |
|---|---|
| `categorie` | `developpement`, `bug`, `reunion`, `redaction`, `analyse_donnees`, `administratif`, `support_client`, `autre` |
| `priorite` | `haute`, `moyenne`, `basse` |
| `bloquant` | `true`, `false` |

Exemple de réponse attendue pour « L'application plante au démarrage sur Android 14 » :

```json
{"categorie": "bug", "priorite": "haute", "bloquant": true}
```

> L'énoncé nomme le premier champ `category`, mais les fichiers de données utilisent `categorie`. C'est ce nom qui est gardé partout.

## 2. Démarche

| Étape | Notebook | Contenu |
|---|---|---|
| **1. Référence** | [etape1_baseline.ipynb](etape1_baseline.ipynb) | Évaluer le modèle de base sur `validation.jsonl` (7 exemples) |
| **2. Fine-tuning** | [etape2_finetuning_lora.ipynb](etape2_finetuning_lora.ipynb) | Entraîner l'adaptateur LoRA sur `train.jsonl` (24 exemples), l'enregistrer, le recharger, l'évaluer, comparer, puis le fusionner avec le modèle de base |

Les deux notebooks utilisent la même fonction `evaluer` de [utils.py](utils.py), donc les scores sont comparables.

### Configuration de l'entraînement

| Paramètre | Valeur |
|---|---|
| `r` | 16 |
| `lora_alpha` | 32 |
| `lora_dropout` | 0.05 |
| `target_modules` | `all-linear` |
| Paramètres entraînés | 18,5 M sur 1 562 M (1,18 %) |
| Epochs | 5 |
| Batch effectif | 8 |
| Learning rate | 2e-4 |

## 3. Résultats

Résultats obtenus en local sur une RTX 4060 Laptop (8 Go, bfloat16).

### Scores sur `validation.jsonl`

| Critère | Modèle de base | Base + LoRA | Gain du LoRA | Modèle fusionné |
|---|---:|---:|---:|---:|
| JSON valide | 100 % | 100 % | 0 pt | 100 % |
| Catégorie | 57 % | 100 % | +43 pts | 86 % |
| Priorité | 29 % | 57 % | +29 pts | 57 % |
| Bloquant | 100 % | 71 % | −29 pts | 71 % |
| **Tout correct** | **14 %** | **57 %** | **+43 pts** | **43 %** |

![Scores avant et après fine-tuning](results/comparaison.png)

### Courbe de loss

![Loss d'entraînement et de validation](results/courbe_loss.png)

La loss de validation descend de 0,115 à 0,038 à l'epoch 3, puis remonte légèrement (0,048 à l'epoch 5) : c'est un début de surapprentissage. Avec `load_best_model_at_end=True`, c'est le modèle de l'epoch 3 qui est gardé.

### Test sur de nouvelles descriptions

Ces trois phrases sont absentes des données. Elles sont testées avec le modèle fusionné :

| Tâche | `categorie` | `priorite` | `bloquant` |
|---|---|---|---|
| Le site affiche une page blanche pour tous les utilisateurs depuis une heure | `bug` | `moyenne` | `true` |
| Préparer l'ordre du jour de la réunion budget de mardi | `reunion` | `moyenne` | `false` |
| Ajouter un mode sombre dans l'application, quand on aura le temps | `developpement` | `moyenne` | `false` |

## 4. Interprétation

### Ce qui s'améliore

- **Les catégories** : base + LoRA les trouve toutes, contre 4 sur 7 avant.
- **Le format** : le JSON était déjà valide, mais le modèle de base ajoutait souvent un champ `description` non demandé. Il a disparu après le fine-tuning.

### Ce qui reste difficile

- **`bloquant` a régressé** : 2 erreurs, contre 0 avant. Le plantage Android est prédit non bloquant et la demande de remboursement est prédite bloquante. Une cause possible est le manque d'exemples : 4 tâches bloquantes seulement sur les 24 de `train.jsonl`.
- **La priorité** : encore 3 erreurs sur 7. Sur les nouvelles descriptions, le modèle répond toujours `moyenne`, alors qu'on attendrait plutôt `haute` pour la page blanche et `basse` pour le mode sombre.

### Pourquoi le modèle fusionné donne un score différent

`merge_and_unload()` ajoute l'adaptateur aux poids du modèle de base : W' = W + (α/r)·B·A. Le modèle fusionné se recharge ensuite sans `peft`, mais il pèse 3,1 Go, contre 74 Mo pour l'adaptateur seul.

Il donne la même réponse que base + LoRA sur 6 exemples sur 7. Seule la question « Quel est le meilleur restaurant près de la gare ? » passe de `autre` à `reunion`.

La fusion est correcte : l'écart vient de l'**arrondi des poids en bfloat16**. Le modèle adapté hésitait déjà entre les deux catégories (45 % contre 40 %), et l'arrondi les met à égalité (41 % chacune).

## 5. Limites

- **Peu d'exemples de validation** : avec 7 exemples, une seule réponse change un score de 14 points. Les résultats montrent une tendance, pas une mesure précise.
- **Pas de jeu de test séparé** : les exemples de validation servent aussi à choisir le meilleur epoch.

Pour aller plus loin, il faudrait plus de données, surtout des tâches bloquantes, et un jeu de test séparé.

## 6. Exécution

### Sur Google Colab (GPU T4)

1. Ouvrir `etape1_baseline.ipynb` et choisir un environnement d'exécution avec GPU.
2. Exécuter toutes les cellules.
3. Faire de même avec `etape2_finetuning_lora.ipynb`.

Les premières cellules installent les bibliothèques et téléchargent les fichiers nécessaires depuis ce dépôt. L'étape 2 se compare à la référence `results/baseline.json` du dépôt, calculée sur RTX 4060.

### En local (Windows, GPU NVIDIA)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt ipykernel
```

Exécuter ensuite les deux notebooks dans l'ordre. Prévoir au moins 15 Go libres sur le disque pour la fusion.

## 7. Structure du dépôt

```
├── data/
│   ├── train.jsonl              # 24 exemples d'entraînement
│   └── validation.jsonl         # 7 exemples de validation
├── results/
│   ├── baseline.json            # scores du modèle de base
│   ├── finetune.json            # scores de base + LoRA
│   ├── comparaison.png          # graphique avant / après
│   └── courbe_loss.png          # loss d'entraînement et de validation
├── captures/                    # captures des notebooks exécutés
├── utils.py                     # predire() et evaluer(), communs aux deux étapes
├── etape1_baseline.ipynb        # étape 1 : modèle de base
├── etape2_finetuning_lora.ipynb # étape 2 : LoRA, comparaison, fusion
├── requirements.txt
└── GUIDE_GIT.md                 # étapes et commandes Git
```

`adaptateur/`, `modele_fusionne/` et `checkpoints/` ne sont pas versionnés : ils sont lourds et le notebook de l'étape 2 les recrée.

## 8. Captures

| Étape | Capture |
|---|---|
| 1.2 | [Évaluation du modèle de base](captures/1_evaluation_base.png) |
| 2.2 | [Entraînement](captures/2_entrainement.png) |
| 2.4 | [Évaluation du modèle adapté](captures/3_evaluation_lora.png) |
| 2.4 | [Comparaison avant / après](captures/4_comparaison.png) |
| 2.5 | [Fusion et test du modèle fusionné](captures/5_fusion.png) |
