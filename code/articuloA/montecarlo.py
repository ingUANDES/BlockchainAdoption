"""Monte Carlo del programa de la Proposición 1, todas las aristas (sección 2).

No usa el material de los autores.

    python montecarlo.py [--salida resultados]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from estimadores import resolver_proposicion1

SEMILLA = 20261221


def simular(sigma, T, rng):
    """Redes estables W(t) con M(t) caminata aleatoria."""
    n = sigma.shape[0]
    l, V = np.linalg.eigh(sigma)
    M = np.zeros((n, n))
    redes = []
    for _ in range(T):
        M = M + rng.normal(size=(n, n))
        S = V.T @ ((M + M.T) / 2) @ V
        redes.append(V @ (S / (l[:, None] + l[None, :])) @ V.T)
    return np.array(redes)


def main(salida):
    rng = np.random.default_rng(SEMILLA)
    filas = []
    for n, T, replicas in [(20, 50, 3), (20, 500, 3), (46, 50, 2)]:
        for c in (1, 10, 100):
            for r in range(replicas):
                l0 = np.geomspace(c, 1, n)
                l0 /= l0.sum()
                Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
                redes = simular(Q @ np.diag(l0) @ Q.T, T, rng)
                S, _ = resolver_proposicion1(np.diff(redes, axis=0),
                                             mascara=np.ones((n, n)))
                e = np.linalg.eigvalsh(S)[::-1]
                filas.append((n, T, c, r, e[0] / max(e[-1], 1e-12), e[-1], l0.min()))
    df = pd.DataFrame(filas, columns=["n", "T", "true_cond", "rep", "est_cond",
                                      "est_min_eig", "true_min_eig"])
    print(df.groupby(["n", "T", "true_cond"])[["est_cond", "est_min_eig",
                                               "true_min_eig"]].median().to_string())
    Path(salida).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(salida) / "montecarlo_prop1_jalan.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--salida", default=Path(__file__).parent / "resultados")
    main(p.parse_args().salida)
