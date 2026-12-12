"""Fonctions communes aux étapes 1 et 2 : lecture des données, prédiction, évaluation.

Les deux notebooks importent ce fichier pour que le modèle de base et le modèle
fine-tuné soient évalués exactement avec les mêmes critères.
"""
import json

import torch

CLES = ["categorie", "priorite", "bloquant"]


def lire_jsonl(chemin):
    with open(chemin, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def predire(model, tokenizer, msgs, max_new_tokens=64):
    """Génère la réponse brute du modèle pour msgs (system + user, sans la réponse attendue)."""
    texte = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    entree = tokenizer(texte, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        sortie = model.generate(
            **entree,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    nouveaux = sortie[0][entree["input_ids"].shape[1]:]
    return tokenizer.decode(nouveaux, skip_special_tokens=True)


def lire_pred(response_brut):
    """Convertit la réponse en dict. Retourne None si ce n'est pas un objet JSON valide."""
    texte = response_brut.strip().replace("```json", "").replace("```", "").strip()
    try:
        pred = json.loads(texte)
    except json.JSONDecodeError:
        return None
    if not isinstance(pred, dict):
        return None
    return pred


def evaluer(model, tokenizer, test_data, titre="Évaluation", afficher=True):
    """Évalue le modèle sur test_data et retourne les taux de réussite (entre 0 et 1)."""
    ok = {"json_valide": 0, "categorie": 0, "priorite": 0, "bloquant": 0, "exact": 0}

    for example in test_data:
        msgs = example["messages"]
        question = msgs[1]["content"]
        attendu = json.loads(msgs[-1]["content"])
        response_brut = predire(model, tokenizer, msgs[:-1])
        pred = lire_pred(response_brut)

        if afficher:
            print("*" * 50)
            print("Question:", question)
            print("Attendu: ", attendu)
            print("Pred:    ", pred if pred is not None else f"JSON INVALIDE -> {response_brut!r}")

        if pred is None:
            continue
        ok["json_valide"] += 1
        bons = {k: pred.get(k) == attendu[k] for k in CLES}
        for k in CLES:
            ok[k] += bons[k]
        ok["exact"] += all(bons.values())

    n = len(test_data)
    res = {k: v / n for k, v in ok.items()}
    print(f"\n=== {titre} ({n} exemples) ===")
    print(f"  JSON valide           : {res['json_valide']:.0%}")
    print(f"  catégorie correcte    : {res['categorie']:.0%}")
    print(f"  priorité correcte     : {res['priorite']:.0%}")
    print(f"  bloquant correct      : {res['bloquant']:.0%}")
    print(f"  correspondance exacte : {res['exact']:.0%}")
    return res
