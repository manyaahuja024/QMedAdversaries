import time
import numpy as np
import torch


class DifferentialEvolutionPixelAttack:

    def __init__(
        self,
        model,
        device,
        max_queries=2000,
        population_size=32,
        F=0.8,
        CR=0.7,
        restarts=2,
        seed=11
    ):

        self.model = model
        self.device = device

        self.max_queries = max_queries
        self.population_size = population_size

        self.F = F
        self.CR = CR

        self.restarts = restarts

        self.seed = seed

    # ========================================================
    # Model scoring
    # ========================================================

    @torch.no_grad()
    def score_image(
        self,
        image
    ):

        x = torch.tensor(
            image,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        logits = self.model(x)

        probs = torch.softmax(
            logits,
            dim=1
        )[0]

        return probs.detach().cpu().numpy()

    # ========================================================
    # Untargeted margin
    # ========================================================

    def margin(
        self,
        probabilities,
        true_label
    ):

        true_probability = (
            probabilities[true_label]
        )

        other = np.delete(
            probabilities,
            true_label
        )

        max_other = np.max(other)

        return (
            true_probability -
            max_other
        )

    # ========================================================
    # Success test
    # ========================================================

    def is_success(
        self,
        probabilities,
        true_label
    ):

        return (
            np.argmax(probabilities)
            != true_label
        )

    # ========================================================
    # Candidate construction
    # ========================================================

    def decode(
        self,
        vector,
        image,
        l0
    ):

        candidate = image.copy()

        used = set()

        coords = []

        for j in range(l0):

            raw_row = vector[
                3 * j
            ]

            raw_col = vector[
                3 * j + 1
            ]

            value = vector[
                3 * j + 2
            ]

            row = int(
                np.floor(
                    raw_row * 28
                )
            )

            col = int(
                np.floor(
                    raw_col * 28
                )
            )

            row = np.clip(
                row,
                0,
                27
            )

            col = np.clip(
                col,
                0,
                27
            )

            # Duplicate-coordinate repair.
            coordinate = (
                row,
                col
            )

            if coordinate in used:

                found = False

                for rr in range(28):

                    for cc in range(28):

                        if (
                            rr,
                            cc
                        ) not in used:

                            coordinate = (
                                rr,
                                cc
                            )

                            found = True
                            break

                    if found:
                        break

            used.add(
                coordinate
            )

            coords.append(
                coordinate
            )

            row, col = coordinate

            candidate[
                row,
                col
            ] = np.float32(
                np.clip(
                    value,
                    0.0,
                    1.0
                )
            )

        return candidate, coords

    # ========================================================
    # Random individual
    # ========================================================

    def random_individual(
        self,
        l0,
        rng
    ):

        vector = rng.random(
            3 * l0
        ).astype(
            np.float32
        )

        return vector

    # ========================================================
    # Population initialization
    # ========================================================

    def initialize_population(
        self,
        l0,
        rng
    ):

        return np.stack([
            self.random_individual(
                l0,
                rng
            )
            for _ in range(
                self.population_size
            )
        ])

    # ========================================================
    # Mutation + crossover
    # ========================================================

    def mutate(
        self,
        population,
        target_index,
        rng
    ):

        n = len(population)

        choices = [
            i
            for i in range(n)
            if i != target_index
        ]

        a, b, c = rng.choice(
            choices,
            size=3,
            replace=False
        )

        mutant = (
            population[a]
            + self.F *
            (
                population[b]
                -
                population[c]
            )
        )

        return np.clip(
            mutant,
            0.0,
            1.0
        )

    def crossover(
        self,
        target,
        mutant,
        rng
    ):

        trial = target.copy()

        forced = rng.integers(
            0,
            len(target)
        )

        for j in range(
            len(target)
        ):

            if (
                rng.random()
                < self.CR
                or j == forced
            ):

                trial[j] = mutant[j]

        return trial

    # ========================================================
    # Attack
    # ========================================================

    def attack(
        self,
        image,
        true_label,
        l0
    ):

        start_time = time.perf_counter()

        image = np.asarray(
            image,
            dtype=np.float32
        )

        original = image.copy()

        clean_probabilities = (
            self.score_image(
                original
            )
        )

        queries = 1

        if self.is_success(
            clean_probabilities,
            true_label
        ):

            return {
                "success": False,
                "already_misclassified": True,
                "first_success_query": None,
                "queries": queries,
                "runtime_seconds":
                    time.perf_counter()
                    - start_time
            }

        global_best = None
        global_best_margin = np.inf

        rng = np.random.default_rng(
            self.seed
        )

        for restart in range(
            self.restarts
        ):

            if queries >= self.max_queries:
                break

            population = (
                self.initialize_population(
                    l0,
                    rng
                )
            )

            scores = np.full(
                self.population_size,
                np.inf,
                dtype=np.float64
            )

            for i in range(
                self.population_size
            ):

                if queries >= self.max_queries:
                    break

                candidate, _ = (
                    self.decode(
                        population[i],
                        original,
                        l0
                    )
                )

                probabilities = (
                    self.score_image(
                        candidate
                    )
                )

                queries += 1

                score = self.margin(
                    probabilities,
                    true_label
                )

                scores[i] = score

                if self.is_success(
                    probabilities,
                    true_label
                ):

                    runtime = (
                        time.perf_counter()
                        - start_time
                    )

                    return {
                        "success": True,
                        "first_success_query": queries,
                        "queries": queries,
                        "runtime_seconds": runtime,
                        "minimum_l0": l0,
                        "perturbation_linf": float(
                            np.max(
                                np.abs(
                                    candidate
                                    - original
                                )
                            )
                        ),
                        "perturbation_l1": float(
                            np.sum(
                                np.abs(
                                    candidate
                                    - original
                                )
                            )
                        ),
                        "candidate": candidate
                    }

                if score < global_best_margin:

                    global_best_margin = score
                    global_best = candidate.copy()

            # ------------------------------------------------
            # Evolution
            # ------------------------------------------------

            while (
                queries <
                self.max_queries
            ):

                improved = False

                for i in range(
                    self.population_size
                ):

                    if queries >= self.max_queries:
                        break

                    mutant = self.mutate(
                        population,
                        i,
                        rng
                    )

                    trial = self.crossover(
                        population[i],
                        mutant,
                        rng
                    )

                    candidate, _ = (
                        self.decode(
                            trial,
                            original,
                            l0
                        )
                    )

                    probabilities = (
                        self.score_image(
                            candidate
                        )
                    )

                    queries += 1

                    trial_score = self.margin(
                        probabilities,
                        true_label
                    )

                    # Success.
                    if self.is_success(
                        probabilities,
                        true_label
                    ):

                        runtime = (
                            time.perf_counter()
                            - start_time
                        )

                        return {
                            "success": True,
                            "first_success_query": queries,
                            "queries": queries,
                            "runtime_seconds": runtime,
                            "minimum_l0": l0,
                            "perturbation_linf": float(
                                np.max(
                                    np.abs(
                                        candidate
                                        - original
                                    )
                                )
                            ),
                            "perturbation_l1": float(
                                np.sum(
                                    np.abs(
                                        candidate
                                        - original
                                    )
                                )
                            ),
                            "candidate": candidate
                        }

                    if (
                        trial_score
                        <
                        scores[i]
                    ):

                        population[i] = trial

                        scores[i] = (
                            trial_score
                        )

                        improved = True

                        if (
                            trial_score
                            <
                            global_best_margin
                        ):

                            global_best_margin = (
                                trial_score
                            )

                            global_best = (
                                candidate.copy()
                            )

                if not improved:
                    break

        runtime = (
            time.perf_counter()
            - start_time
        )

        return {
            "success": False,
            "first_success_query": None,
            "queries": queries,
            "runtime_seconds": runtime,
            "minimum_l0": None,
            "perturbation_linf": None,
            "perturbation_l1": None,
            "candidate": global_best
        }