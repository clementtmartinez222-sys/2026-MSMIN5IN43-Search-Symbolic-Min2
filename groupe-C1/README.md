# Nom du projet

## Groupe

| Membre | Contribution principale |
|---|---|
| Clément MARTINEZ | Arnaud MANIGANDAGOPAL |

## Sujet

- **Identifiant du catalogue :** C1
- **Problématique :** C1 — Paysages d'optimisation : caractériser, visualiser, prédire la performance
- **MVP :** Un pipeline reproductible en Python qui évalue 7 problèmes de référence à travers 4 indicateurs de paysage de fitness, compare 5 métaheuristiques sous un budget fixe de 5 000 évaluations, et quantifie le lien entre la structure du paysage et le classement des algorithmes via des corrélations de rang de Spearman.

## Architecture

Le projet est structuré dans le répertoire `groupe-C1/` autour de quatre modules principaux :

- **`src/benchmarks.py`** : définit les 7 problèmes d'optimisation (Sphere, Rosenbrock, Rastrigin, Ackley, Schwefel, TSP et QAP) et les encapsule dans un compteur strict (`TrackedProblem`) qui lève une exception `BudgetExhausted` dès que `MAX_EVALUATIONS` est atteint.
- **`src/landscape.py`** : sonde chaque problème par marches aléatoires et échantillonnage uniforme pour extraire les 4 indicateurs FLA : l'autocorrélation au pas 1 ($r_1$), la métrique de dispersion ($DM$), le contenu en information ($H(\varepsilon)$) et la corrélation fitness-distance ($FDC$).
- **`src/algorithms.py`** : implémente nos 5 métaheuristiques sous budget contraint (*Random Search*, *Hill Climbing*, *Simulated Annealing*, *Genetic Algorithm* et *Differential Evolution* / *Recherche Tabou*).
- **`src/run_project.py`** : orchestre l'ensemble des exécutions sur plusieurs graines aléatoires (*seeds*), calcule les rangs moyens, évalue les corrélations de Spearman entre indicateurs et performances, et génère les tableaux `.csv` et figures `.png` dans `results/`.

## Installation

```bash
git clone <https://github.com/jsboigeEPF/2026-MSMIN5IN43-Search-Symbolic-Min2.git>
cd 2026-MSMIN5IN43-Search-Symbolic-Min2

# Créer et activer un environnement virtuel
python -m venv .venv
source .venv/bin/activate 

# Installer les dépendances
pip install -r groupe-C1/requirements.txt

# Configurer les variables d'environnement locales
cp groupe-C1/.env.example groupe-C1/.env
```

Figez les versions dans un fichier de dépendances ou un lockfile adapté à votre écosystème. Copiez `.env.example` vers `.env`, puis renseignez localement les valeurs. Ne commitez jamais `.env`.

## Utilisation

```bash
#mkdir -p groupe-C1/results
#cd groupe-C1/results
#python ../src/run_project.py
```

## Tests

```bash
#pytest groupe-C1/tests/ -v
```

Indiquez les résultats obtenus et les cas d'échec couverts.

## Résultats et évaluation

Baseline : La recherche aléatoire pure (Random Search, RS) sert de baseline pour mesurer le gain réel apporté par l'exploitation de la structure du paysage.

Protocole : Dimension $D = 10$ pour les fonctions continues, $N = 15$ villes pour le TSP et $N = 12$ installations pour le QAP. Chaque paire (algorithme, problème) est évaluée sur 10 répétitions (graines distinctes) avec un budget maximal de 5 000 évaluations.

Métriques : Meilleure fitness obtenue, rang moyen de chaque algorithme par problème (de 1 à 5) et corrélation de rang de Spearman ($\rho$) entre les indicateurs FLA et les rangs des algorithmes.

Interprétation : Sur les paysages lisses et unimodaux (Sphere, Rosenbrock), l'autocorrélation est proche de $1$ ($r_1 \approx 0.99$) et les méthodes d'exploitation locale (Hill Climbing, DE) dominent largement la baseline RS. À l'inverse, sur les paysages très multimodaux (Rastrigin, Schwefel, Ackley), la hausse de l'entropie $H(\varepsilon)$ et de la dispersion $DM$ pénalise fortement le Hill Climbing qui se retrouve piégé dans des optima locaux, au profit des approches à population (DE, GA) et du Recuit Simulé (SA).

Cas défavorables : Sur Rosenbrock, bien que l'autocorrélation locale $r_1$ soit élevée, la présence d'une vallée étroite et incurvée ralentit fortement le Hill Climbing par rapport à DE, montrant qu'un indicateur local seul ne suffit pas à capturer l'anisotropie du paysage. De même, sur le QAP, la forte rugosité du voisinage réduit l'écart de performance entre la recherche tabou et le recuit simulé sous un budget court.

## Limites et plan B

Limites connues : Le calcul de la corrélation fitness-distance ($FDC$) suppose de connaître l'optimum global (ou une excellente approximation) à l'avance, ce qui n'est pas réaliste sur un problème boîte noire inconnu. De plus, l'échantillonnage nécessaire au calcul des indicateurs FLA consomme des évaluations qui, en conditions réelles, devraient être déduites du budget total alloué au solveur.Coût et dépendances : Aucune API payante ni ressource externe n'est requise ; l'ensemble des calculs tourne localement sur CPU via numpy, scipy, pandas et matplotlib.Plan B : En cas de contrainte de temps lors de la présentation, les résultats pré-calculés sauvegardés dans groupe-C1/results/*.csv permettent d'afficher immédiatement tous les tableaux et graphiques depuis le notebook notebooks/exploration_fla.ipynb, ou de relancer une démonstration allégée en réduisant N_REPETITIONS=2 et MAX_EVALUATIONS=1000 dans .env.

## Répartition du travail

MARTINEZ : Conception et implémentation du banc de test et du mécanisme de contrôle strict du budget (src/benchmarks.py), ainsi que développement des 5 métaheuristiques pour les espaces continus et combinatoires (src/algorithms.py).

MANIGANDAGOPAL : Implémentation des 4 indicateurs d'analyse de paysage de fitness (src/landscape.py) et développement du pipeline expérimental principal, des statistiques de corrélation et de la génération des figures (src/run_project.py).

## Licence et références

Licence : Code développé dans le cadre du cours MSMIN5IN43 — Métaheuristiques et calcul évolutionnaire (EPF), sous licence MIT. Les instances de problèmes combinatoires (TSP, QAP) sont générées synthétiquement de manière déterministe via numpy.random.

Références :

Weinberger, E. (1990). Correlated and uncorrelated fitness landscapes and how to tell the difference. Biological Cybernetics, 63(5), 325–336.

Vassilev, V. K., Fogarty, T. C., & Miller, J. F. (2000). Information characteristics and the structure of landscapes. Evolutionary Computation, 8(1), 31–60.

Lunacek, M., & Whitley, D. (2006). The dispersion metric and the CMA evolution strategy. Proceedings of GECCO, 477–484.

Jones, T., & Forrest, S. (1995). Fitness distance correlation as a measure of problem difficulty for genetic algorithms. Proceedings of ICGA, 184–192.
