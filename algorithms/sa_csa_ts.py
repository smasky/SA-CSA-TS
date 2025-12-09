from UQPyL.optimization import Algorithm, Population, CSA
from UQPyL.problems import Problem
from UQPyL.utility.verbose import Verbose
from UQPyL.surrogates.rbf import RBF
from UQPyL.DoE import LHS

import numpy as np

class SA_CSA_TS(Algorithm):
    
    name = "SA-CSA-TS"
    type = "EA" 
    def __init__(self, alpha: float = 0.10, beta: float = 0.15, M: int = 3,
                 nPop: int = 50, nInit: int = 300, K: int =10,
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
        self.setPara('M', M)
        self.setPara('nPop', nPop)
        self.setPara('nInit', nInit)
        self.setPara('K', K)
        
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
        
        locIdx = problem.varType == 1
        conIdx = problem.varType == 0
        locUb = problem.ub[locIdx]
        locLb = problem.lb[locIdx]
        locNum = np.sum(locIdx)
        
        K = self.getParaVal('K')
        
        archive = {}
        cSize = int(nInit/K)
        for i in range(1, K+1):
            archive[i] = {}
            archive[i]['tabu'] = []
            archive[i]['decs'] = xInit[i*cSize:(i+1)*cSize]
            archive[i]['objs'] = yInit[i*cSize:(i+1)*cSize]
            archive[i]['bestDec'] = archive[i]['decs'][archive[i]['objs'].argmin()]
            archive[i]['bestObj'] = archive[i]['objs'].min()
        
        self.FEs = nInit
        
        pop = Population(xInit, yInit)
        
        self.record(pop)
        
        step = 3
        
        while self.checkTermination():
            
            # fit surrogate
            for i, surr in enumerate(surrogates):
                surr.fit(xInit, res_archive[:, i])
            
            # first stage
            lBestDecs = np.zeros((K, problem.nInput))
            for i in range(1, K+1):
                locs = archive[i]['bestDec'][locIdx]
                
                def objFunc(X):
                    X_ = np.zeros((X.shape[0], problem.nInput))
                    X_[:, locIdx] = locs
                    X_[:, conIdx] = X
                    return np.sum(surrogates[i].predict(X_), axis=1).reshape(-1, 1)
                
                subProblem = Problem(problem.nInput - locNum, 1, problem.ub, problem.lb, objFunc = objFunc, 
                                     varType = problem.varType, varSet = problem.varSet)
                
                csa = CSA(maxFEs = 10000, saveFlag = False, verboseFlag = False, logFlag = False)
                res = csa.run(subProblem)
                
                lBestDecs[i-1, locIdx] = locs
                lBestDecs[i-1, conIdx] = res.bestDecs
            
            res = self.problem.evaluate(lBestDecs)
            res_archive = np.concatenate([res_archive, res['ext']], axis = 0)
            
            for i in range(1, K+1):
                archive[i]['decs'] = np.concatenate([archive[i]['decs'], lBestDecs[i-1, :]], axis = 0)
                archive[i]['objs'] = np.concatenate([archive[i]['objs'], res['objs']], axis = 0)
                archive[i]['bestDec'] = archive[i]['decs'][archive[i]['objs'].argmin()]
                archive[i]['bestObj'] = archive[i]['objs'].min()
            
            pop = pop.merge(Population(lBestDecs, res['objs']))
            
            #reconstruction
            for i, surr in enumerate(surrogates):
                surr.fit(xInit, res_archive[:, i])
            
            # second stage
            lBestDecs = np.zeros((K, problem.nInput))
            for i in range(1, K+1):
                
                bestDec = archive[i]['bestDec']
                locs = bestDec[locIdx]
                
                steps = np.random.randint(1, step+1, size = locNum).reshape(1, -1)
                locs = locs + steps
                locs = np.clip(locs, locLb, locUb)
            
                bestDec[locIdx] = locs
                
                lBestDecs[i-1, :] = bestDec
            
            res = self.problem.evaluate(lBestDecs)
            res_archive = np.concatenate([res_archive, res['ext']], axis = 0)
            
            for i in range(1, K+1):
                archive[i]['decs'] = np.concatenate([archive[i]['decs'], lBestDecs[i-1, :]], axis = 0)
                archive[i]['objs'] = np.concatenate([archive[i]['objs'], res['objs']], axis = 0)
                
                if archive[i]['bestObj'] < res['objs'][i-1]:
                    locs = lBestDecs[i-1, locIdx]
                    archive[i]['tabu'].append(locs)
                
            pop = pop.merge(Population(lBestDecs, res['objs']))
            self.record(pop)
            
            self.FEs += K * 2

                
                
                
                
                
                
                
            
            
            
            
            
                
                
                
                
            
            
                
            
        
        