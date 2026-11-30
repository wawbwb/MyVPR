"""Exactly reuse v3 Anchored-CCF and EMA-Res; no QCM instantiated."""
from pathlib import Path
import importlib.util
from torch import nn

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("modular_v3_structures",ROOT/"logs/chapter3_modular_reuse_v3/model.py")
v3=importlib.util.module_from_spec(spec);spec.loader.exec_module(v3)
AnchoredCCF=v3.AnchoredCCF
EMARes=v3.EMARes


class ModularReuse(v3.ModularReuse):
    def __init__(self,arm):
        nn.Module.__init__(self)
        flags={"arm_a":(True,False),"arm_b":(False,True),"arm_ab":(True,True),"arm_ab_loss":(True,True)}
        a,b=flags[arm]
        neck,spatial=AnchoredCCF(),EMARes()
        self.a=neck if a else None
        self.b=spatial if b else None
        self.c=None
