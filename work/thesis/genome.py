"""Miyazaki's genome (interleaved voxel type and phase per cell) and its genetic operators."""
import math
import random
from dataclasses import dataclass

import numpy as np
from evogym import has_actuator, is_connected

WIDTH = 7
N_GENES = 2 * WIDTH * WIDTH
VOXEL_TYPES = [0, 1, 2, 3, 4]
ACTUATORS = (3, 4)
PHASE_MIN, PHASE_MAX = 0.0, 2 * math.pi


@dataclass
class Genome:
    genes: list

    @property
    def body(self):
        return np.array(self.genes[0::2]).reshape(self.width, self.width)

    @property
    def width(self):
        return math.isqrt(len(self.genes) // 2)

    @property
    def actuator_phases(self):
        types, phases = self.genes[0::2], self.genes[1::2]
        return [phase for voxel, phase in zip(types, phases) if voxel in ACTUATORS]

    def copy(self):
        return Genome(list(self.genes))


def is_viable(genome):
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
    while not is_viable(genome):
        for i in range(len(genome.genes)):
            if rng.random() < rate and i % 2 == 0:
                genome.genes[i] = different_type(genome.genes[i], rng)
    return genome


def random_population(size, rng, repair_rate, width=WIDTH):
    n_genes = 2 * width * width
    population = [Genome([random_type(rng) if i % 2 == 0 else random_phase(rng) for i in range(n_genes)])
                  for _ in range(size)]
    for genome in population:
        repair(genome, rng, repair_rate)
    return population


def breeding_rng(rng, ga_seed):
    return rng if ga_seed is None else random.Random(f"ga:{ga_seed}")


def mutate(genome, rng, rate):
    for i in range(len(genome.genes)):
        if rng.random() < rate:
            if i % 2 == 0:
                genome.genes[i] = different_type(genome.genes[i], rng)
            else:
                genome.genes[i] = different_phase(genome.genes[i], rng)
    return repair(genome, rng, rate)


def crossover(first, second, rng, repair_rate):
    cut = rng.randint(1, len(first.genes) - 1)
    first.genes[cut:], second.genes[cut:] = second.genes[cut:], first.genes[cut:]
    return repair(first, rng, repair_rate), repair(second, rng, repair_rate)
