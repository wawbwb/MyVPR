"""Preserve the static cluster prefix and add four current AB rivals."""
import numpy as np
from scripts.clean_joint_v2_mining import plan_balanced


def hybrid_plan(model,agg,bank,frozen,plan,block):
    rows=plan[block*256:(block+1)*256]
    if block==0:
        return dict(batches=[r["places"] for r in rows],refresh=False)
    mined=plan_balanced(model,agg,bank,frozen,42,block)
    batches=[];pairs=[]
    for row in rows:
        places=list(row["places"][:12])
        anchors=sorted(places,key=lambda p:(float(mined["margins"][p]),p))[:4]
        row_pairs=[]
        for a in anchors:
            rival=next(int(n) for n in mined["rivals"][a] if int(n) not in places)
            places.append(rival);row_pairs.append([a,rival])
        assert len(places)==len(set(places))==16
        assert places[:12]==row["places"][:12]
        batches.append(places);pairs.append(row_pairs)
    return dict(batches=batches,pairs=pairs,margins=mined["margins"],
                rivals=mined["rivals"],hardest_view=mined["hardest_view"],refresh=True)
