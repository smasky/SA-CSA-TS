import os, sys

project_root = os.path.dirname(os.path.abspath(__file__))  # experiments/
project_root = os.path.dirname(project_root)

sys.path.insert(0, project_root)

from cases.case3 import case3

# run SA-CSA
from algorithms.sa_csa import SA_CSA
sa_csa = SA_CSA(nInit = 20)
sa_csa.run(case3)


# run CSA
# from UQPyL.optimization import CSA
# csa = CSA(maxFEs = 20000)
# csa.run(case3)

# run GA
# from UQPyL.optimization import GA
# ga = GA(maxFEs = 20000)
# ga.run(case3)