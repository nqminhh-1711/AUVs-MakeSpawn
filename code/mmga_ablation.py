"""Controlled component removals; production MemeticGA remains unchanged."""
from auv_mm_ga import MemeticGA, canonical

VARIANTS = {
    'full': 'Full mmGA',
    'no_crossover': 'No mEAX',
    'no_mutation': 'No mutation',
    'no_vnd': 'No VND (all)',
    'no_restart': 'No restart',
    'no_diversity': 'No diversity rank',
    'random_parents': 'Random parents',
    'no_crossover_no_vnd': 'No mEAX + no VND',
}


class AblationMMGA(MemeticGA):
    def __init__(self, *args, variant='full', **kwargs):
        if variant not in VARIANTS:
            raise ValueError(f'Unknown ablation: {variant}')
        self.variant = variant
        if variant == 'no_restart':
            kwargs['stagnation'] = kwargs.get('n_generations', 150) + 1
        if variant == 'random_parents':
            kwargs['parent_selection'] = 'random'
        if variant == 'no_mutation':
            kwargs['mutation_rate'] = 0.0
        if variant in ('no_vnd', 'no_crossover_no_vnd'):
            kwargs.update(vnd_budget=0, init_vnd_budget=0, ejection_budget=0)
        super().__init__(*args, **kwargs)
        self.config['ablation_variant'] = variant
        self.operator_calls = dict(crossover=0, mutation=0, vnd=0, selection=0)

    def crossover(self, first, second):
        if self.variant in ('no_crossover', 'no_crossover_no_vnd'):
            # Two unchanged parents replace up to gamma=2 recombinant candidates.
            # The ordinary mutation stage remains enabled, including clone mutation.
            return [canonical(first), canonical(second)][:self.config['gamma']]
        self.operator_calls['crossover'] += 1
        return super().crossover(first, second)

    def mutate(self, routes, force=False):
        if self.variant == 'no_mutation':
            # Disable forced mutation as well as the probability-based branch.
            return routes
        self.operator_calls['mutation'] += 1
        return super().mutate(routes, force=force)

    def vnd(self, routes, budget=None):
        if self.variant in ('no_vnd', 'no_crossover_no_vnd'):
            return routes
        self.operator_calls['vnd'] += 1
        return super().vnd(routes, budget)

    def survivors(self, population, count):
        if self.variant == 'no_diversity':
            return sorted(set(population), key=lambda r: (self.score(r), r))[:count]
        return super().survivors(population, count)

    def select_parents(self, population):
        self.operator_calls['selection'] += 1
        return super().select_parents(population)
