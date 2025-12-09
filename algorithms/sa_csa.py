from UQPyL.optimization import Algorithm, Population, CSA
from UQPyL.problems import Problem
from UQPyL.utility.verbose import Verbose
from UQPyL.surrogates.rbf import RBF
from UQPyL.DoE import LHS

import numpy as np

class SA_CSA(Algorithm):
    
    name = "SA-CSA"
    type = "EA" 
    def __init__(self, alpha: float = 0.10, beta: float = 0.15, M: int = 3,
                 nPop: int = 50, nInit: int = 300,
                 maxIterTimes: int=  1000,
                 maxFEs: int = 2000,
                 maxTolerateTimes: int = 1000, tolerate: float = 1e-6, 
                 verboseFlag: bool = True, verboseFreq: int = 1, logFlag: bool = False, saveFlag: bool=True):
        
        super().__init__(maxIterTimes = maxIterTimes, maxFEs = maxFEs, 
                            maxTolerateTimes = maxTolerateTimes, tolerate = tolerate, 
                                verboseFlag = verboseFlag, verboseFreq = verboseFreq, 
                                    logFlag = logFlag, saveFlag = saveFlag)
        
        # Set user-defined parameters
        self.setPara('alpha', alpha)
        self.setPara('beta', beta)
        self.setPara('nInit', nInit)
        self.setPara('M', M)
        self.setPara('nPop', nPop)
    
    
    @Verbose.decoratorRun
    def run(self, problem):
        
        lhs = LHS()
        
        self.problem = problem
        
        self.FEs = 0; self.iters = 0; self.tolerateTimes = 0
        
        nInit = self.getParaVal('nInit')
        
        xInit = lhs.sample(nInit, problem = self.problem)
        res = self.problem.evaluate(xInit)
        res_archive = res['ext']
        yInit = res['objs']
        nWell = res_archive.shape[1]
        
        #initialize surrogate models
        surrogates = [RBF() for _ in range(nWell)]
        
        def objFunc(X):
            objs_ = np.zeros((X.shape[0], nWell))
            for i in range(nWell):
                objs_[:, i] = surrogates[i].predict(X).ravel()
            return np.sum(objs_, axis=1).reshape(-1, 1)
            
        subProblem = Problem(problem.nInput, 1, problem.ub, problem.lb, objFunc = objFunc, 
                             varType = problem.varType, varSet = problem.varSet)
        
        self.FEs = nInit
        
        pop = Population(xInit, yInit)
        
        self.record(pop)
        
        while self.checkTermination():
            
            # fit surrogate
            for i, surr in enumerate(surrogates):
                surr.fit(xInit, res_archive[:, i])
            
            csa = CSA(maxFEs = 10000, saveFlag = False, verboseFlag = False, logFlag = False)
            res = csa.run(subProblem)
            
            lBestDec = res.bestDecs
            
            dist = np.linalg.norm(pop.decs - lBestDec, axis=1)
            min_dist = np.min(dist)
            if min_dist < 1e-3:
                lBestDec = lhs.sample(10, problem = self.problem)[np.random.randint(0, 10)]
            
            res = self.problem.evaluate(lBestDec)
            res_archive = np.concatenate([res_archive, res['ext']], axis = 0)
            
            offSpring = Population(lBestDec, res['objs'])
            pop = pop.merge(offSpring)
            
            self.record(pop)
            
            self.FEs += 1