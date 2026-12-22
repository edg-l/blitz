"""The random source of the generators, and the one that gives each program habits.

A generator that rolls the same dice at every choice makes programs that all hold a
little of everything. `Habits` skews each place in the generator that asks for a random
number, differently per program: some options never come up, some thresholds are nearly
always met. Two programs then differ in kind and not only in detail, and one of them has
sixteen shifts in a row.

Every answer it gives is one `random.Random` could have given, so whatever a generator
rules out by construction stays ruled out.

`SWARM=1` in the environment turns it on. The gates leave it off, and their programs are
the ones their seeds have always made.
"""
import os
import random
import sys


class Habits(random.Random):
    def __init__(self, seed):
        super().__init__(seed)
        self._program = seed
        self._sites = {}

    def _site(self):
        """This program's habits at the line of the generator that is asking."""
        frame = sys._getframe(2)
        key = (frame.f_code.co_name, frame.f_lineno)
        if key not in self._sites:
            self._sites[key] = random.Random(f"{self._program} {key}")
            self._sites[key].bend = self._sites[key].choice([0.25, 1, 1, 4])
            self._sites[key].kept = {}
        return self._sites[key]

    def random(self):
        """A number in [0, 1) that leans low, high or neither way at this line."""
        return min(super().random() ** self._site().bend, 1 - 2**-53)

    def getrandbits(self, k):
        # Stated because a subclass with only `random` has its integers drawn from it.
        return super().getrandbits(k)

    def choice(self, seq):
        site = self._site()
        # Now and then from everything, so a generator that draws until something
        # fits always gets it.
        if super().random() < 0.1:
            return super().choice(seq)
        kept = site.kept
        for i in range(len(seq)):
            if i not in kept:
                kept[i] = site.random() < 0.5
        return super().choice([x for i, x in enumerate(seq) if kept[i]] or seq)


def source(seed):
    """The random source for the program `seed` names."""
    if os.environ.get("SWARM") != "1":
        return random.Random(seed)
    return Habits(seed)
