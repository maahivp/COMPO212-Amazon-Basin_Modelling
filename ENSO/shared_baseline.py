# shared rk4 model with amo disabled
from pathlib import Path
import numpy as np
import amo_three_tank_v4 as core

PARAMS = core.PARAMS
NINO34 = core.NINO34
W_ET = core.W_ET

def load_data():
    core.DATA_DIR = str(Path(__file__).resolve().parent)
    return core.load_data()

def simulate(P, PET, p, Q0, Qout, Eout):
    # enso adjustment is already applied to the inputs
    core.run_one(P, PET, np.zeros(len(P)), np.r_[p, 0.0, 0.0], Q0, Qout, Eout)

def run(df, p):
    Q, E = np.empty(len(df)), np.empty(len(df))
    simulate(df.P.to_numpy(), df.PET.to_numpy(), p, df.Q.dropna().iloc[0], Q, E)
    return Q, E
