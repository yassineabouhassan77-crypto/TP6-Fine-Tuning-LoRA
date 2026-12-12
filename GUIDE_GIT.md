# Guide Git — TP6 Fine-tuning LoRA

## Structure du dépôt

```
TP6-Fine-Tuning-LoRA/
├── data/
│   ├── train.jsonl              # 24 exemples d'entraînement
│   └── validation.jsonl         # 7 exemples de validation
├── utils.py                     # predire() et evaluer(), communs aux deux étapes
├── etape1_baseline.ipynb        # Étape 1 : modèle de base, résultat de référence
├── etape2_finetuning_lora.ipynb # Étape 2 : LoRA, comparaison, fusion
├── results/
│   ├── baseline.json            # scores de l'étape 1
│   ├── finetune.json            # scores de l'étape 2
│   └── courbe_loss.png          # loss entraînement / validation
├── captures/                    # captures d'écran pour le rendu
├── requirements.txt
└── GUIDE_GIT.md
```

Non versionnés (voir `.gitignore`) : le PDF du cours, `finetune_classification.ipynb`,
`adaptateur/`, `modele_fusionne/`, `checkpoints/`, `.venv/`, `.ipynb_checkpoints/`.

## Étapes et messages de commit

Un commit par étape, message au format `<étape> : <description>`.

| Étape | Contenu |
|---|---|
| 0   | `.gitignore`, `requirements.txt`, `GUIDE_GIT.md`, `data/`, `captures/` |
| 1.1 | `utils.py` + configuration et chargement des données (étape 1) |
| 1.2 | évaluation du modèle de base, `results/baseline.json` |
| 2.1 | préparation des données prompt / completion, configuration LoRA |
| 2.2 | entraînement, `results/courbe_loss.png` |
| 2.3 | sauvegarde puis rechargement de l'adaptateur |
| 2.4 | évaluation du modèle fine-tuné, comparaison, `results/finetune.json` |
| 2.5 | fusion de l'adaptateur et sauvegarde du modèle fusionné |

## Commandes

Première fois (le remote `origin` est déjà configuré) :

```bash
git add .gitignore requirements.txt GUIDE_GIT.md data/ captures/.gitkeep
git commit -m "0 : .gitignore, requirements.txt, GUIDE_GIT.md"
git push -u origin main
```

Ensuite, à chaque étape :

```bash
git status                      # vérifier ce qui a changé
git add <fichiers de l'étape>
git commit -m "1.2 : évaluation du modèle de base"
git push
```

Vérifications utiles :

```bash
git log --oneline               # historique des étapes
git check-ignore -v adaptateur/ # confirmer qu'un dossier est bien ignoré
```

## Colab depuis VS Code

Le kernel Colab s'exécute sur une machine distante : il ne voit pas les fichiers locaux.
La première cellule de chaque notebook télécharge `data/` et `utils.py` depuis GitHub
s'ils sont absents. Il faut donc **pousser avant d'exécuter** sur Colab, et le dépôt doit être public.
