import os
import shutil
import numpy as np
import pandas as pd
import flopy

from UQPyL.problems import Problem


conc_obs = np.loadtxt("./obs/case3_obs.txt")

mf6exe = "./bin/mf6.exe"

length_units = "meters"
time_units = "days"


def read_active_cells_with_zone(filename="./cases/case3_active_cells_with_zone.txt"):
    """
    Layer Row Col Zone
    0     0   97  4
    ...
    """
    data = np.loadtxt(filename, skiprows=1, dtype=int)
    return data  # shape (N, 4)

def read_index_file(filename):

    nums = []
    with open(filename, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            import re
            vs = re.findall(r"\d+", line)
            if vs:
                nums.append(int(vs[0]))
    return nums

active_data = read_active_cells_with_zone()
active_cells = active_data[:, :3]   # (N, 3) -> layer,row,col
cell_zones   = active_data[:, 3]    # (N,)

layers = active_cells[:, 0]
rows   = active_cells[:, 1]
cols   = active_cells[:, 2]

nlay = layers.max() + 1
nrow = rows.max() + 1
ncol = cols.max() + 1

delr = 30.0
delc = 30.0
delz = 30.0
top  = 30.0
botm = top - delz

idomain = np.zeros((nlay, nrow, ncol), dtype=np.int32)
for lay, r, c in active_cells:
    idomain[lay, r, c] = 1

zone_array = np.zeros((nlay, nrow, ncol), dtype=int)
for (lay, r, c), z in zip(active_cells, cell_zones):
    zone_array[lay, r, c] = z
    
left_head_numbers  = read_index_file("./cases/case3_left.txt")
right_head_numbers = read_index_file("./cases/case3_right.txt")

source_grid_numbers = [2260, 1865, 1373]

obs_grid_numbers    = [2651, 2038, 1642, 3508, 2444, 3224, 2386, 3768, 1342]
monitorNum = 9

def gridnum_to_rc(num):
    
    idx = num - 1
    lay, r, c = active_cells[idx]
    return int(lay), int(r), int(c)

source_cells = [gridnum_to_rc(n) for n in source_grid_numbers]

obs_cells = [gridnum_to_rc(n) for n in obs_grid_numbers]
nobs = len(obs_cells)

porosity = 0.25
al = 40.0
ah = 15.0

source_concentration = 1e6 
source_rate = 1.0 

conNum = 3       
conPeriod = 20     

H_left_value = 97.4
H_right_value = 83.1


def locate_source_cell(SI, SJ):

    r = int(round(nrow - SJ))
    c = int(round(SI))

    r = max(0, min(nrow - 1, r))
    c = max(0, min(ncol - 1, c))

    if idomain[0, r, c] == 1:
        return 0, r, c

    for rad in range(1, 5):
        for dr in range(-rad, rad + 1):
            for dc in range(-rad, rad + 1):
                rr = r + dr
                cc = c + dc
                if 0 <= rr < nrow and 0 <= cc < ncol:
                    if idomain[0, rr, cc] == 1:
                        return 0, rr, cc

    return 0, r, c


def create_and_run_model(x, sim_name="case3", sim_ws="./case3_prj"):
    
    if os.path.isdir(sim_ws):
        shutil.rmtree(sim_ws)
    os.makedirs(sim_ws, exist_ok=True)
    
    x = np.asarray(x).ravel()
    K1, K2, K3, K4 = x[:4]
    
    K_array = np.zeros((nlay, nrow, ncol), dtype=float)
    K_array[zone_array == 1] = K1
    K_array[zone_array == 2] = K2
    K_array[zone_array == 3] = K3
    K_array[zone_array == 4] = K4
    
    SI1, SJ1 = x[4:6]
    S1P = x[6:11]
    SI2, SJ2 = x[11:13]
    S2P = x[13:18]
    SI3, SJ3 = x[18:20]
    S3P = x[20:]
    
    src1 = locate_source_cell(SI1, SJ1)
    src2 = locate_source_cell(SI2, SJ2)
    src3 = locate_source_cell(SI3, SJ3)
    source_cells = np.array([src1, src2, src3])  # shape (3,3)
    
    conRelease = np.zeros((conNum, conPeriod))
    conRelease[:, 0:5] = np.vstack([S1P, S2P, S3P]) * source_concentration

    conQ = np.zeros((conNum, conPeriod))
    conQ[:, 0:5] = 1.0
    
    perlen = [180.0] * conPeriod
    nstp   = [180] * conPeriod
    tsmult = [1.0] * conPeriod
    tdis_rc = [(perlen[i], nstp[i], tsmult[i]) for i in range(conPeriod)]


    avg_head = 0.5 * (H_left_value + H_right_value)
    strt = np.ones((nlay, nrow, ncol), dtype=np.float64) * avg_head


    sim = flopy.mf6.MFSimulation(
        sim_name=sim_name,
        sim_ws=sim_ws,
        exe_name=mf6exe,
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
        k=K_array,
        k33=K_array,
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
    for num in left_head_numbers:
        lay, r, c = gridnum_to_rc(num)
        chdspd.append([(lay, r, c), H_left_value])

    for num in right_head_numbers:
        lay, r, c = gridnum_to_rc(num)
        chdspd.append([(lay, r, c), H_right_value])

    chdspd = {0: chdspd}

    flopy.mf6.ModflowGwfchd(
        gwf,
        maxbound=len(chdspd[0]),
        stress_period_data=chdspd,
        save_flows=False,
        pname="CHD-1",
        filename=f"{gwfname}.chd",
    )

    wel_spd = {}
    for iper in range(conPeriod):
        pds = []
        for j in range(conNum):
            lay, r, c = source_cells[j]
            q  = conQ[j, iper]
            c0 = conRelease[j, iper]
            if q != 0.0:
                pds.append([(lay, r, c), q, c0])
        wel_spd[iper] = pds

    flopy.mf6.ModflowGwfwel(
        gwf,
        print_input=False,
        print_flows=False,
        stress_period_data=wel_spd,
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

    sourcerecarray = [("WEL-1", "AUX", "CONCENTRATION")]
    flopy.mf6.ModflowGwtssm(
        gwt,
        sources=sourcerecarray,
        filename=f"{gwtname}.ssm",
    )

    obsList = []
    for i, (lay, r, c) in enumerate(obs_cells):
        name = f"obs{i+1}"
        obsList.append([name, "concentration", (lay, r, c)])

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
    conc_sim = conc.iloc[179::180].values / 1000.0

    return conc_sim

# x = [22.9, 16.8, 22.2, 17.8, 17, 46, 72.2, 45.1, 31.7, 20.4, 15.7, 19, 51, 21.3, 64.9, 43.2, 
#      35.2, 27.6, 24, 57, 13.7, 16.9, 60.5, 35.7, 31.8]

nInput = 25
nOutput = 1

ub = [35, 35, 35, 35, 29, 59, 100, 100, 100, 100, 100, 29, 59, 100, 100, 100, 100, 100, 29, 59, 100, 100, 100, 100, 100]
lb = [15, 15, 15, 15, 30, 41, 0, 0, 0, 0, 0, 30, 41, 0, 0, 0, 0, 0, 30, 41, 0, 0, 0, 0, 0]
varType = [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]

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

case3 = Problem(nInput = nInput, nOutput = nOutput, 
                 ub = ub, lb = lb, varType = varType,
                 evaluate = evaluate,
                 name = "case3")

# case3.evaluate(np.array(x).reshape(1, -1))