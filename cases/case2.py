import os
import shutil
import numpy as np
import flopy
import pandas as pd

from UQPyL.problems import Problem


conc_obs = np.loadtxt('./obs/case2_obs.txt')

mf6exe = "./bin/mf6.exe"
length_units = "meters"
time_units = "days"

# basic parameters for case 1

nlay = 1; nrow = 16; ncol = 24
delr = 50; delc = 50; delz = 20
top = 20; botm = 0
porosity = 0.25
k = 18.1
al = 40
ah = 15

strt=np.ones((nlay,nrow,ncol),dtype=np.float64) * 38

idomain = np.ones((nlay,nrow,ncol),dtype=np.int32)

contaminant = 7.456
conNum = 3
conPeriod = 20

monitorNum = 7
monitorLoc = np.array([[8,12], [8,20], [2,19], [12,18], [5,15], [1,11], [13,10]])

def create_and_run_model(x, sim_name = "case2", sim_ws = "./case2_prj"):
    
    if os.path.isdir(sim_ws):
        shutil.rmtree(sim_ws)
    os.makedirs(sim_ws, exist_ok=True)
    
    x = x.ravel()
    H1 = x[0]; H2 = x[1]; K = x[2]
    SI1 = x[3]; SJ1 = x[4]; S1P = x[5:10]
    SI2 = x[10]; SJ2 = x[11]; S2P = x[12:17]
    SI3 = x[17]; SJ3 = x[18]; S3P = x[19:]
    
    left = np.linspace(H1, H1, nrow)
    right = np.linspace(H2, H2, nrow)
    strt[0, :, 0] = left
    strt[0, :, -1] = right
    
    conLoc = np.array([[nrow-SJ1, SI1], [nrow-SJ2, SI2], [nrow-SJ3, SI3]]).astype(int)
    
    conRelease = np.zeros((3, conPeriod))
    conRelease[:, 0:5] = np.vstack([S1P, S2P, S3P]) * 1e6
    
    conQ = np.zeros((3, conPeriod))
    conQ[:, 0:5] = np.ones((3, 5))
    
    obsList = []
    for i in range(monitorNum):
        name = f"{monitorLoc[i, 1]}_{16-monitorLoc[i, 0]}"
        obsList.append([name, "concentration", (0, monitorLoc[i, 0], monitorLoc[i, 1])])
    
    spd = {}
    for i in range(conPeriod):
        pds = []
        for j in range(conNum):
            sub = [(0, conLoc[j,0], conLoc[j, 1]), conQ[j, i], conRelease[j, i]]
            pds.append(sub)
        spd[i] = pds
    
    perlen = [180] * conPeriod
    nstp = [180] * conPeriod
    tsmult = [1.0] * conPeriod
    tdis_rc = [(perlen[i], nstp[i], tsmult[i]) for i in range(conPeriod)]
    
    c0 = 0
    cncspd = [[(0, 0, 0), c0]]
    
    ###
    
    sim = flopy.mf6.MFSimulation(
        sim_name = sim_name,
        sim_ws = sim_ws,
        exe_name = mf6exe,
    )
    
    flopy.mf6.ModflowTdis(
        sim,
        nper=conPeriod,
        perioddata=tdis_rc,
        time_units=time_units,
    )
    
    gwfname = f"gwf_{sim_name}"
    gwf = flopy.mf6.ModflowGwf(
        sim,
        modelname=gwfname,
        save_flows=True,
        model_nam_file=f"{gwfname}.nam",
    )
    
    imsgwf = flopy.mf6.ModflowIms(
        sim,
        print_option="SUMMARY",
        outer_dvclose=1e-6,
        outer_maximum=100,
        under_relaxation="NONE",
        inner_maximum=300,
        inner_dvclose=1e-6,
        rcloserecord=1e-6,
        linear_acceleration="CG",
        scaling_method="NONE",
        reordering_method="NONE",
        relaxation_factor=1.0,
        filename=f"{gwfname}.ims",
    )
    
    sim.register_ims_package(imsgwf, [gwf.name])
    
    flopy.mf6.ModflowGwfdis(
        gwf,
        length_units=length_units,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=delr,
        delc=delc,
        top=top,
        botm=botm,
        idomain=idomain,
        filename=f"{gwfname}.dis",
    )
    
    icelltype = 1
    flopy.mf6.ModflowGwfnpf(
        gwf,
        save_flows=False,
        icelltype=icelltype,
        k=K,
        k33=K,
        save_specific_discharge=True,
        filename=f"{gwfname}.npf",
    )
    
    flopy.mf6.ModflowGwfic(
        gwf,
        strt=strt,
        filename=f"{gwfname}.ic",
    )

    flopy.mf6.ModflowGwfsto(
        gwf,
        ss=0.0,
        sy=0.0,
        iconvert=icelltype,
        filename=f"{gwfname}.sto",
    )
    
    chdspd = []
    for i in range(nrow):
        chdspd.append([(0, i, 0), left[i]])
        chdspd.append([(0, i, ncol - 1), right[i]])
    chdspd = {0: chdspd}

    flopy.mf6.ModflowGwfchd(
        gwf,
        maxbound=len(chdspd[0]),
        stress_period_data=chdspd,
        save_flows=False,
        pname="CHD-1",
        filename=f"{gwfname}.chd",
    )
    
    flopy.mf6.ModflowGwfwel(
        gwf,
        print_input=False,
        print_flows=False,
        stress_period_data=spd,
        save_flows=False,
        auxiliary="CONCENTRATION",
        pname="WEL-1",
        filename=f"{gwfname}.wel",
    )

    flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord=f"{gwfname}.hds",
        budget_filerecord=f"{gwfname}.bud",
        headprintrecord=[("COLUMNS", 10, "WIDTH", 15, "DIGITS", 6, "GENERAL")],
        saverecord=[("HEAD", "LAST"), ("BUDGET", "LAST")],
        printrecord=[("HEAD", "LAST"), ("BUDGET", "LAST")],
    )
    
    gwtname = f"gwt_{sim_name}"
    gwt = flopy.mf6.MFModel(
        sim,
        model_type="gwt6",
        modelname=gwtname,
        model_nam_file=f"{gwtname}.nam",
    )
    gwt.name_file.save_flows = True

    imsgwt = flopy.mf6.ModflowIms(
        sim,
        print_option="SUMMARY",
        outer_dvclose=1e-6,
        outer_maximum=100,
        under_relaxation="NONE",
        inner_maximum=300,
        inner_dvclose=1e-6,
        rcloserecord=1e-6,
        linear_acceleration="BICGSTAB",
        scaling_method="NONE",
        reordering_method="NONE",
        relaxation_factor=1.0,
        filename=f"{gwtname}.ims",
    )
    sim.register_ims_package(imsgwt, [gwt.name])

    flopy.mf6.ModflowGwtdis(
        gwt,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=delr,
        delc=delc,
        top=top,
        botm=botm,
        idomain=idomain,
        filename=f"{gwtname}.dis",
    )

    sconc = 0.0
    flopy.mf6.ModflowGwtic(
        gwt,
        strt=sconc,
        filename=f"{gwtname}.ic",
    )

    flopy.mf6.ModflowGwtadv(
        gwt,
        scheme="TVD",
        filename=f"{gwtname}.adv",
    )

    flopy.mf6.ModflowGwtdsp(
        gwt,
        xt3d_off=True,
        alh=al,
        ath1=ah,
        filename=f"{gwtname}.dsp",
    )

    flopy.mf6.ModflowGwtmst(
        gwt,
        porosity=porosity,
        first_order_decay=False,
        decay=None,
        decay_sorbed=None,
        sorption=None,
        bulk_density=None,
        distcoef=None,
        filename=f"{gwtname}.mst",
    )

    flopy.mf6.ModflowGwtcnc(
        gwt,
        maxbound=len(cncspd),
        stress_period_data=cncspd,
        save_flows=False,
        pname="CNC-1",
        filename=f"{gwtname}.cnc",
    )

    sourcerecarray = [("WEL-1", "AUX", "CONCENTRATION")]
    flopy.mf6.ModflowGwtssm(
        gwt,
        sources=sourcerecarray,
        filename=f"{gwtname}.ssm",
    )
    
    obsdict = {"obs_conc.csv": obsList}
    flopy.mf6.ModflowUtlobs(
        gwt,
        print_input=False,
        continuous=obsdict,
    )

    flopy.mf6.ModflowGwfgwt(
        sim,
        exgtype="GWF6-GWT6",
        exgmnamea=gwfname,
        exgmnameb=gwtname,
        filename=f"{sim_name}.gwfgwt",
    )
        
    sim.write_simulation(silent = True)
    success, buff = sim.run_simulation(silent = True)
    
    obs_file = os.path.join(sim_ws, "obs_conc.csv")
    df = pd.read_csv(obs_file)
    
    conc = df.iloc[:, 1:]
    conc_sim = conc.iloc[179::180].values / 1000
    
    return conc_sim

def evaluate(X):
    
    objs = np.zeros((X.shape[0], 1))
    
    errs = np.zeros((X.shape[0], monitorNum))
    for i, x in enumerate(X):
        try:
            conc_sim = create_and_run_model(x)
            diff = conc_sim - conc_obs 
            rmse_per_obs = np.sqrt(np.mean(diff ** 2, axis=0))
            errs[i] = rmse_per_obs
            objs[i] = np.sum(rmse_per_obs)
        except:
            objs[i] = 1e6
            errs[i] = 1e3
    
    return {'objs': objs, 'ext': errs}

nInput = 24
nOutput = 1
ub = [50, 40, 35, 7, 14, 100, 100, 100, 100, 100, 7, 14, 100, 100, 100, 100, 100, 7, 14, 100, 100, 100, 100, 100]
lb = [40, 30, 15, 2, 4, 0, 0, 0, 0, 0, 2, 4, 0, 0, 0, 0, 0, 2, 4, 0, 0, 0, 0, 0]
t = [0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]

# x = [42.7, 35.3, 18.1, 4, 9, 21.1, 52.2, 13.1, 40.5, 21.9,
#      6, 6, 14.3, 5.1, 29.6, 14.2, 39.7, 5, 12,
#      32.2, 25.2, 6.8, 18.7, 23.2]

case2 = Problem(nInput = nInput, nOutput = nOutput, 
                 ub = ub, lb = lb, varType = t,
                 evaluate = evaluate,
                 name = "case2")


