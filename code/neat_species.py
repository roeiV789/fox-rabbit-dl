"""Online compatibility groups and fitness sharing for asexual rescues."""
from collections import Counter


def distance(a, b):
    # Equal coefficients for excess and disjoint genes, so count their union.
    left, right = a.genes, b.genes
    matching = left.keys() & right.keys()
    unmatched = len(left) + len(right) - 2 * len(matching)
    delta = sum(abs(left[k].weight - right[k].weight) for k in matching)
    return 6 * unmatched / max(len(left), len(right)) + delta / max(1, len(matching))


def fitness(life, now):
    return 3 * life.offspring + life.meals + 0.01 * (now - life.born)


class Species:
    def __init__(self):
        self.members = {}  # rabbit ID -> species ID
        self.representatives = {}  # species ID -> living rabbit ID
        self.next_id = 1

    def assign(self, uid, genomes, threshold):
        best = None
        for sid, rep in self.representatives.items():
            d = distance(genomes[uid], genomes[rep])
            if d <= threshold and (best is None or d < best[0]):
                best = (d, sid)
        if best is None:
            sid = self.next_id
            self.next_id += 1
            self.representatives[sid] = uid
        else:
            sid = best[1]
        self.members[uid] = sid

    def remove(self, uid):
        sid = self.members.pop(uid)
        if self.representatives[sid] == uid:
            del self.representatives[sid]
            for other, group in self.members.items():
                if group == sid:
                    self.representatives[sid] = other
                    break

    def refresh(self, genomes, threshold):
        # Representatives may have changed after captures. Keep surviving IDs stable.
        reps = set(self.representatives.values())
        for uid in genomes:
            if uid not in reps:
                self.assign(uid, genomes, threshold)

    def rescue_order(self, lives, now, rng):
        """Weighted sampling without replacement, before spawning any children."""
        sizes = Counter(self.members.values())
        pool = list(lives)
        weights = [fitness(life, now) / sizes[self.members[life.uid]] for life in pool]
        while pool:
            if not any(weights):
                # Newly initialized populations have no fitness yet.
                weights = [1 / sizes[self.members[life.uid]] for life in pool]
            i = rng.choices(range(len(pool)), weights=weights)[0]
            weights.pop(i)
            yield pool.pop(i)
