"""Mede o tempo de uma avaliacao nos cantos do espaco de busca (12 por instancia)."""
import itertools
import time

import numpy as np

from src.optimization.problem import INSTANCES, LOWER, UPPER, SVMProblem


def main():
    for instancia in INSTANCES:
        problem = SVMProblem(instancia)
        print(f"== {instancia}")
        for k, c, g in itertools.product((0.5, 1.5, 2.5), (LOWER[0], UPPER[0]), (LOWER[1], UPPER[1])):
            x = np.array([c, g, k])
            t0 = time.perf_counter()
            r = problem.evaluate(x)
            dt = time.perf_counter() - t0
            print(f"k={int(k)} logC={c:+.0f} logG={g:+.0f}  f1={r.f1:.3f} sv={r.sv_ratio:.2f} "
                  f"viavel={r.feasible!s:5} fit={r.fitness:.3f}  {dt:5.2f}s")


if __name__ == "__main__":
    main()
