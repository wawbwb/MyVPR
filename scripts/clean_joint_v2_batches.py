"""High-coverage shared schedules, with two added anchors and two rivals."""
import numpy as np


def balanced_batches(margin, rival, seed, block):
    logits = -np.clip(margin.astype(np.float64), -.2, .5)/.25
    weights = np.exp(logits-logits.max())
    weights /= weights.sum()
    rng = np.random.default_rng(np.random.SeedSequence([seed, block]))
    order = np.random.default_rng(seed).permutation(4096)
    queue = np.roll(order, -(3072*block % 4096))
    # Randomize the covered slice, preserving cross-block coverage.
    queue = np.concatenate((rng.permutation(queue[:3072]), rng.permutation(queue[3072:])))
    batches, ranks = [], []
    for step in range(256):
        places = queue[step*12:step*12+12].tolist()
        for _ in range(2):
            prob = weights.copy()
            prob[places] = 0
            prob /= prob.sum()
            anchor = int(rng.choice(4096, p=prob))
            places.append(anchor)
            rank, neighbor = next((i,int(n)) for i,n in enumerate(rival[anchor]) if int(n) not in places)
            places.append(neighbor)
            ranks.append(rank+1)
        assert len(places) == len(set(places)) == 16
        batches.append(places)
    assert len(set(np.asarray(batches)[:, :12].flatten()))==3072
    return dict(batches=batches,ranks=np.asarray(ranks),weights=weights,base_queue=queue)
