"""Miyazaki's genome and its genetic operators: random creation, mutation, one-point crossover and repair.

A genome describes a robot on a square grid, 7×7 by default (Miyazaki's). Every cell has two genes, stored
interleaved in one flat list (98 genes at 7×7):

    [type of cell 0, phase of cell 0, type of cell 1, phase of cell 1, ...]   cells in row-major order, row 0 = top

- type: 0 empty, 1 rigid, 2 soft, 3 horizontal actuator, 4 vertical actuator
- phase: actuation phase in [0, 2π), rounded to 2 decimals. Only cells that are actuators use theirs; the others
  are inert but still inherited and mutated.

The flat list is kept (instead of separate body and phase arrays) because Miyazaki's crossover cuts it at one
point, which can split a cell's type from its phase. Every operator draws its random numbers in the same order
as his code, so the same seed gives the same initial population as his archive.
"""
import math
import random
from dataclasses import dataclass

import numpy as np
from evogym import has_actuator, is_connected

WIDTH = 7                      # Miyazaki's grid; other widths only through random_population(width=…)
N_GENES = 2 * WIDTH * WIDTH
VOXEL_TYPES = [0, 1, 2, 3, 4]
ACTUATORS = (3, 4)
PHASE_MIN, PHASE_MAX = 0.0, 2 * math.pi


@dataclass
class Genome:
    genes: list

    @property
    def body(self):
        """The voxel-type grid, row 0 at the top (EvoGym's structure array)."""
        return np.array(self.genes[0::2]).reshape(self.width, self.width)

    @property
    def width(self):
        """Grid width, from the number of genes (2 per cell)."""
        return math.isqrt(len(self.genes) // 2)

    @property
    def actuator_phases(self):
        """Phases of the actuator cells in row-major order, which is EvoGym's actuator order."""
        types, phases = self.genes[0::2], self.genes[1::2]
        return [phase for voxel, phase in zip(types, phases) if voxel in ACTUATORS]

    def copy(self):
        return Genome(list(self.genes))


def is_viable(genome):
    """EvoGym can simulate the body: all voxels connected, and at least one actuator."""
    return has_actuator(genome.body) and is_connected(genome.body)


def random_type(rng):
    return VOXEL_TYPES[rng.randint(0, len(VOXEL_TYPES) - 1)]


def random_phase(rng):
    return round(rng.uniform(PHASE_MIN, PHASE_MAX), 2)


def different_type(old, rng):
    others = [t for t in VOXEL_TYPES if t != old]
    return others[rng.randint(0, len(others) - 1)]


def different_phase(old, rng):
    new = old
    while new == old:
        new = random_phase(rng)
    return new


def repair(genome, rng, rate):
    """Until the body is viable, mutate each type gene with probability `rate` (Miyazaki's check_and_mutation).

    A random number is drawn for every gene, phase genes included, though only type genes change.
    """
    while not is_viable(genome):
        for i in range(len(genome.genes)):
            if rng.random() < rate and i % 2 == 0:
                genome.genes[i] = different_type(genome.genes[i], rng)
    return genome


def random_population(size, rng, repair_rate, width=WIDTH):
    """`size` random genomes, all created first and then repaired in turn, in Miyazaki's order."""
    n_genes = 2 * width * width
    population = [Genome([random_type(rng) if i % 2 == 0 else random_phase(rng) for i in range(n_genes)])
                  for _ in range(size)]
    for genome in population:
        repair(genome, rng, repair_rate)
    return population


def breeding_rng(rng, ga_seed):
    """The generator for everything after generation 0 (tournament pairs, crossover, mutation, the random judge).

    `rng` has just created generation 0. With ga_seed None it simply continues, as in Miyazaki's code. With a
    ga_seed, breeding gets its own stream, so runs can share a generation 0 and still differ in the GA's draws
    (the noise reference for comparing judges). The string seed keeps the stream apart from random.Random(ga_seed),
    which may be some run's generation-0 stream.
    """
    return rng if ga_seed is None else random.Random(f"ga:{ga_seed}")


def mutate(genome, rng, rate):
    """Each gene changes with probability `rate` to a different value of its kind; then the body is repaired."""
    for i in range(len(genome.genes)):
        if rng.random() < rate:
            if i % 2 == 0:
                genome.genes[i] = different_type(genome.genes[i], rng)
            else:
                genome.genes[i] = different_phase(genome.genes[i], rng)
    return repair(genome, rng, rate)


def crossover(first, second, rng, repair_rate):
    """One-point crossover: the genes from a random cut point onwards are swapped. Both children are repaired."""
    cut = rng.randint(1, len(first.genes) - 1)
    first.genes[cut:], second.genes[cut:] = second.genes[cut:], first.genes[cut:]
    return repair(first, rng, repair_rate), repair(second, rng, repair_rate)
