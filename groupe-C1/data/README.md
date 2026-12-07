# Données et Instances de Test

Ce projet n'utilise aucun fichier de données externe volumineux.

- **Problèmes continus** (`Sphere`, `Rosenbrock`, `Rastrigin`, `Ackley`, `Schwefel`) : définis analytiquement en dimension $D = 10$ dans `src/benchmarks.py`.
- **Problèmes combinatoires** (`TSP` et `QAP`) : les matrices de distances (coordonnées euclidiennes de $N = 15$ villes) et de flux/distances ($N = 12$ installations) sont générées synthétiquement de manière déterministe via `numpy.random.default_rng(seed)` afin de garantir une reproductibilité totale sans dépendre de fichiers binaires.