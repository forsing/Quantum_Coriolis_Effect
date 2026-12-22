# Quantum_Coriolis_Effect 



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
==================================================================
Quantum Coriolis Effect V1
Antisymmetric Rotation Memory
Coriolis Quantum Coupling
Sequential Quantum State
Exact Density Normalization
Exact Global MAP
==================================================================

Loto 7/39

Python 3.11.13
Qiskit 1.4.4
Apple Silicon M1
16 GB RAM

Lokalna simulacija kvantnog sistema.

Bez klasicnog ML regresora.
Bez klasifikatora.
Bez matrice tezina W.
Bez projekcije Statevector -> 7 x 39.
Bez slucajnog generisanja kombinacija.
Bez mesanja istorijskih redova.

Kvantna memorija prenosi amplitudu izmedju
uzastopnih odluka o pripadnosti brojeva
zajednickoj sedmorki.
"""


import random
import math
import itertools

from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector


random.seed(39)
np.random.seed(39)


# ================================================================
# CSV FAJLOVI
# ================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



# ================================================================
# GLOBALNA PODESAVANJA
# ================================================================

N = 39
K = 7

QUBITS = 2

MAX_RUN = 4

TOTAL_COMBINATIONS = math.comb(N, K)

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

DETAILS = False
INTERNAL_CHECKS = True

EPS = 1.0e-14
ATOL = 1.0e-9

LEVEL_RADIUS = 32
LEVEL_COUNT = 2 * LEVEL_RADIUS + 1

EVALUATION_BATCH = 512
MAP_MATRIX_BLOCK = 256

LEFT_SIZE = 19
RIGHT_SIZE = N - LEFT_SIZE


# ================================================================
# PARAMETRI POLJA ROTACIJE
# ================================================================

ROTATION_DECAYS = (
    0.65,
    0.90,
    0.98,
)


# ================================================================
# PARAMETRI KVANTNOG KOLA
# ================================================================

@dataclass(frozen=True)
class QuantumParameters:

    coupling: float
    contrast: float


QUANTUM_GRID = tuple(

    QuantumParameters(
        coupling=coupling,
        contrast=contrast,
    )

    for coupling in (
        -0.60,
        -0.20,
        0.20,
        0.60,
    )

    for contrast in (
        0.025,
        0.075,
        0.150,
    )

)


# ================================================================
# STRUKTURE PODATAKA
# ================================================================

@dataclass
class RotationHistory:

    levels: np.ndarray
    final_generator: np.ndarray
    final_velocity: np.ndarray
    final_coriolis: np.ndarray


@dataclass
class QuantumDistribution:

    zero: np.ndarray
    one: np.ndarray
    initial: np.ndarray
    normalizer: float
    levels: np.ndarray


@dataclass
class Prediction:

    combination: tuple
    probability: float
    score: float
    checked: int
    enumerated_mass: float


@dataclass
class Result:

    path: Path
    decay: float
    parameters: QuantumParameters
    validation_nll: float
    test_nll: float
    prediction: Prediction
    distribution: QuantumDistribution
    history_size: int


# ================================================================
# POMOCNE FUNKCIJE
# ================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def real_array(values, name):

    values = np.asarray(values)

    if np.iscomplexobj(values):

        require(
            np.max(
                np.abs(values.imag)
            ) < ATOL,
            f"{name}: neocekivan imaginarni deo."
        )

        values = values.real

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    require(
        np.all(
            np.isfinite(values)
        ),
        f"{name}: neispravne numericke vrednosti."
    )

    return values


def format_combination(combination):

    return " ".join(
        f"{int(number):02d}"
        for number in combination
    )


def maximum_run(combination):

    values = sorted(
        int(number)
        for number in combination
    )

    if not values:
        return 0

    longest = 1
    current = 1

    for left, right in zip(
        values[:-1],
        values[1:],
    ):

        if right == left + 1:
            current += 1
        else:
            current = 1

        longest = max(
            longest,
            current,
        )

    return longest


def verify_combination(combination):

    require(
        len(combination) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(combination)) == K,
        "NEXT ima duplikate."
    )

    require(
        min(combination) >= 1
        and max(combination) <= N,
        "NEXT je van opsega 1-39."
    )

    require(
        maximum_run(combination) <= MAX_RUN,
        "NEXT ima vise od cetiri uzastopna broja."
    )


# ================================================================
# UCITAVANJE CSV
# ================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"Nedostaje CSV: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            line = (
                line.replace(",", " ")
                .replace(";", " ")
                .replace("\t", " ")
                .replace('"', "")
            )

            tokens = line.split()

            if len(tokens) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem {K} brojeva."
                )

            try:

                numbers = tuple(
                    int(token)
                    for token in tokens
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan broj."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "duplikati."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj van opsega."
                )

            rows.append(
                sorted(numbers)
            )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    require(
        len(draws) >= 100,
        "Nedovoljno istorijskih kola."
    )

    return draws


def make_indicators(draws):

    indicators = np.zeros(
        (len(draws), N),
        dtype=np.bool_,
    )

    indicators[
        np.arange(len(draws))[:, None],
        draws - 1,
    ] = True

    require(
        np.all(
            np.sum(
                indicators,
                axis=1,
            ) == K
        ),
        "Neispravna reprezentacija istorijskih kola."
    )

    return indicators


# ================================================================
# ROTIRAJUCI REFERENTNI SISTEM
# ================================================================

"""
Kolo predstavlja centrirano stanje:

x_t = (indicator_t - K/N) / norm

Brzina promene:

v_t = x_t - x_(t-1)

Antisimetricni generator prelaza:

G_t =
    x_t x_(t-1)^T
    - x_(t-1) x_t^T

Vazi:

G_t^T = -G_t

Promena redosleda dva kola menja
predznak generatora.

Memorija rotacije:

Omega_t =
    decay * Omega_(t-1)
    + sqrt(1-decay^2) * G_t

Koriolisova komponenta:

C_t = -2 Omega_t v_t

Zbog antisimetrije:

v_t^T C_t = 0

Ovo predstavlja geometrijsku adaptaciju
Koriolisovog ubrzanja u prostoru istorijskih
stanja sa 39 koordinata.
"""


def encode_positions(indicators):

    centered = (
        indicators.astype(np.float64)
        - K / N
    )

    norms = np.linalg.norm(
        centered,
        axis=1,
        keepdims=True,
    )

    require(
        np.all(norms > EPS),
        "Istorijsko stanje ima nultu normu."
    )

    return centered / norms


def rotation_generator(
    previous,
    current,
):

    return (
        np.outer(
            current,
            previous,
        )
        - np.outer(
            previous,
            current,
        )
    )


def coriolis_vector(
    omega,
    velocity,
):

    return (
        -2.0
        * np.einsum(
            "ij,j->i",
            omega,
            velocity,
            optimize=False,
        )
    )


def field_to_levels(field):

    # Diskretizacija kontrolnog ugla kvantnog kola.
    # Ne koristi se za zaokruzivanje NEXT brojeva.

    scaled = np.tanh(
        3.0 * field
    )

    levels = np.rint(
        scaled
        * LEVEL_RADIUS
    ).astype(
        np.int16
    )

    levels = np.clip(
        levels,
        -LEVEL_RADIUS,
        LEVEL_RADIUS,
    )

    return levels + LEVEL_RADIUS


def build_rotation_history(
    indicators,
    decay,
):

    require(
        0.0 <= decay < 1.0,
        "Neispravna memorija rotacije."
    )

    positions = encode_positions(
        indicators
    )

    count = len(positions)

    levels = np.full(
        (count, N),
        LEVEL_RADIUS,
        dtype=np.int16,
    )

    omega = np.zeros(
        (N, N),
        dtype=np.float64,
    )

    velocity = np.zeros(
        N,
        dtype=np.float64,
    )

    coriolis = np.zeros(
        N,
        dtype=np.float64,
    )

    injection = math.sqrt(
        1.0 - decay ** 2
    )

    for index in range(
        1,
        count,
    ):

        previous = positions[
            index - 1
        ]

        current = positions[
            index
        ]

        velocity = (
            current - previous
        )

        generator = rotation_generator(
            previous,
            current,
        )

        omega *= decay

        omega += (
            injection
            * generator
        )

        coriolis = coriolis_vector(
            omega,
            velocity,
        )

        levels[index] = (
            field_to_levels(
                coriolis
            )
        )

    require(
        np.allclose(
            omega.T,
            -omega,
            atol=ATOL,
            rtol=0.0,
        ),
        "Operator rotacije nije antisimetrican."
    )

    require(
        abs(
            float(
                np.dot(
                    velocity,
                    coriolis,
                )
            )
        ) < 1.0e-8,
        "Koriolisova komponenta nije ortogonalna brzini."
    )

    return RotationHistory(
        levels=levels,
        final_generator=omega,
        final_velocity=velocity,
        final_coriolis=coriolis,
    )


# ================================================================
# KVANTNA ARHITEKTURA
# ================================================================

"""
Dva kubita:

q0 = kvantna memorija
q1 = pripadnost trenutnog broja sedmorki

Ulaz izlaznog kubita je |0>.

Za svaki broj Qiskit primenjuje:

1. RY rotaciju memorije prema Koriolisovom polju.
2. RY pripremu izlaznog kubita.
3. Kontrolisanu RY interakciju.
4. CX povratnu spregu prema memoriji.

Za rezultat b pripada {0,1}:

A_b = <b|U|0>

A_0 i A_1 su operatori kvantnog instrumenta.

Vazi:

A_0^dagger A_0
+
A_1^dagger A_1
=
I

Nema nezavisnog rangiranja brojeva.

Izbor jednog broja menja stanje memorije
i amplitude svih narednih odluka.
"""


def initial_memory():

    circuit = QuantumCircuit(
        1,
        name="InitialMemory",
    )

    circuit.h(0)

    state = Statevector.from_instruction(
        circuit
    )

    return real_array(
        state.data,
        "Pocetna kvantna memorija",
    )


INITIAL_MEMORY = initial_memory()


def build_quantum_circuit(
    level,
    parameters,
):

    signed_field = (
        int(level) - LEVEL_RADIUS
    ) / LEVEL_RADIUS

    steering = (
        parameters.coupling
        * signed_field
    )

    # Referentni ugao prati kardinalnost 7/39.
    # Konacna raspodela zavisi od memorije,
    # rotacije, interakcije i uslovljavanja.

    base_angle = (
        2.0
        * math.asin(
            math.sqrt(K / N)
        )
    )

    contrast = parameters.contrast

    circuit = QuantumCircuit(
        QUBITS,
        name="CoriolisChoice",
    )

    # q0 - memorija
    # q1 - izlaz

    circuit.ry(
        steering,
        0,
    )

    circuit.ry(
        base_angle - contrast,
        1,
    )

    circuit.cry(
        2.0 * contrast,
        0,
        1,
    )

    circuit.cx(
        1,
        0,
    )

    return circuit


# ================================================================
# QISKIT KVANTNI INSTRUMENT
# ================================================================

@lru_cache(maxsize=None)
def quantum_instrument(
    level,
    parameters,
):

    circuit = build_quantum_circuit(
        level,
        parameters,
    )

    unitary = real_array(
        Operator(circuit).data,
        "Qiskit Coriolis operator",
    )

    require(
        np.allclose(
            unitary.T @ unitary,
            np.eye(4),
            atol=ATOL,
            rtol=0.0,
        ),
        "Kvantno kolo nije unitarno."
    )

    # Qiskit little-endian raspored:
    #
    # |q1 q0>
    #
    # Ulaz q1 = 0:
    # kolone 0 i 1.
    #
    # Izlaz q1 = 0:
    # redovi 0 i 1.
    #
    # Izlaz q1 = 1:
    # redovi 2 i 3.

    zero = unitary[
        0:2,
        0:2,
    ].copy()

    one = unitary[
        2:4,
        0:2,
    ].copy()

    completeness = (
        zero.T @ zero
        + one.T @ one
    )

    require(
        np.allclose(
            completeness,
            np.eye(2),
            atol=ATOL,
            rtol=0.0,
        ),
        "Kvantni instrument nije kompletan."
    )

    return (
        zero,
        one,
    )


@lru_cache(maxsize=None)
def instrument_table(parameters):

    zero = np.empty(
        (LEVEL_COUNT, 2, 2),
        dtype=np.float64,
    )

    one = np.empty(
        (LEVEL_COUNT, 2, 2),
        dtype=np.float64,
    )

    for level in range(
        LEVEL_COUNT
    ):

        zero[level], one[level] = (
            quantum_instrument(
                level,
                parameters,
            )
        )

    return (
        zero,
        one,
    )


# ================================================================
# DIREKTNA QISKIT KONSTRUKCIJA NEXT OPERATORA
# ================================================================

def direct_next_instruments(
    levels,
    parameters,
):

    zero = np.empty(
        (len(levels), 2, 2),
        dtype=np.float64,
    )

    one = np.empty(
        (len(levels), 2, 2),
        dtype=np.float64,
    )

    for index, level in enumerate(
        levels
    ):

        circuit = build_quantum_circuit(
            int(level),
            parameters,
        )

        for memory_basis in range(2):

            input_state = np.zeros(
                4,
                dtype=np.complex128,
            )

            input_state[
                memory_basis
            ] = 1.0

            state = (
                Statevector(input_state)
                .evolve(circuit)
            )

            amplitudes = real_array(
                state.data,
                "NEXT Statevector",
            )

            zero[
                index,
                :,
                memory_basis,
            ] = amplitudes[:2]

            one[
                index,
                :,
                memory_basis,
            ] = amplitudes[2:]

    table_zero, table_one = (
        instrument_table(
            parameters
        )
    )

    require(
        np.allclose(
            zero,
            table_zero[levels],
            atol=ATOL,
            rtol=0.0,
        ),
        "NEXT A0 nije saglasan sa Qiskit operatorom."
    )

    require(
        np.allclose(
            one,
            table_one[levels],
            atol=ATOL,
            rtol=0.0,
        ),
        "NEXT A1 nije saglasan sa Qiskit operatorom."
    )

    return (
        zero,
        one,
    )


# ================================================================
# ZAJEDNICKA KVANTNA RASPODELA
# ================================================================

"""
Za sedmorku S definisemo binarni niz:

b_i = 1 ako i pripada S
b_i = 0 u suprotnom

Kvantna amplituda memorije:

psi(S) =
    A_(39,b39)
    ...
    A_(1,b1)
    psi_0

Neuslovljena verovatnoca:

w(S) = ||psi(S)||^2

Konacna raspodela za tacno sedam brojeva:

P(S) = w(S) / Z_7

Z_7 = sum_{|S|=7} w(S)

Z_7 racunamo egzaktno preko matrica gustine.
"""


def raw_probability(
    zero,
    one,
    initial,
    indicators,
):

    state = initial.copy()

    for index, selected in enumerate(
        indicators
    ):

        operator = (
            one[index]
            if selected
            else zero[index]
        )

        state = operator @ state

    return float(
        np.dot(
            state,
            state,
        )
    )


# ================================================================
# EGZAKTNA NORMALIZACIJA MATRICA GUSTINE
# ================================================================

"""
D_j(k) je zbir nenormalizovanih matrica gustine
svih prefiksa duzine j sa tacno k jedinica.

Rekurzija:

D_(j+1)(k) =
    A_0 D_j(k) A_0^T
    +
    A_1 D_j(k-1) A_1^T

Pocetno stanje:

D_0(0) = |psi_0><psi_0|

Konacna normalizacija:

Z_7 = Tr(D_39(7))

Matrice su realne i simetricne.

Zato je dovoljno cuvati tri vrednosti:

D00, D01, D11
"""


def density_transform(
    a,
    b,
    c,
    operator,
):

    p = operator[:, 0, 0, None]
    q = operator[:, 0, 1, None]
    r = operator[:, 1, 0, None]
    s = operator[:, 1, 1, None]

    out_a = (
        p * p * a
        + 2.0 * p * q * b
        + q * q * c
    )

    out_b = (
        p * r * a
        + (p * s + q * r) * b
        + q * s * c
    )

    out_c = (
        r * r * a
        + 2.0 * r * s * b
        + s * s * c
    )

    return (
        out_a,
        out_b,
        out_c,
    )


def density_normalization_batch(
    zero,
    one,
    initial,
    count=K,
):

    batch, size = zero.shape[:2]

    a = np.zeros(
        (batch, count + 1),
        dtype=np.float64,
    )

    b = np.zeros_like(a)
    c = np.zeros_like(a)

    a[:, 0] = (
        initial[0] ** 2
    )

    b[:, 0] = (
        initial[0] * initial[1]
    )

    c[:, 0] = (
        initial[1] ** 2
    )

    for index in range(size):

        a0, b0, c0 = density_transform(
            a,
            b,
            c,
            zero[:, index],
        )

        a1, b1, c1 = density_transform(
            a,
            b,
            c,
            one[:, index],
        )

        a0[:, 1:] += a1[:, :-1]
        b0[:, 1:] += b1[:, :-1]
        c0[:, 1:] += c1[:, :-1]

        a = a0
        b = b0
        c = c0

    normalizer = (
        a[:, count]
        + c[:, count]
    )

    require(
        np.all(np.isfinite(normalizer)),
        "Neispravna normalizacija matrice gustine."
    )

    require(
        np.all(normalizer > EPS),
        "Masa sektora sedam je nula."
    )

    require(
        np.max(normalizer) <= 1.0 + ATOL,
        "Masa sektora je veca od jedan."
    )

    return normalizer


# ================================================================
# GRUPNA VEROVATNOCA ISTORIJSKIH REZULTATA
# ================================================================

def observed_probability_batch(
    zero,
    one,
    initial,
    targets,
):

    batch, size = targets.shape

    x = np.full(
        batch,
        initial[0],
        dtype=np.float64,
    )

    y = np.full(
        batch,
        initial[1],
        dtype=np.float64,
    )

    for index in range(size):

        operators = np.where(
            targets[
                :,
                index,
                None,
                None,
            ],
            one[:, index],
            zero[:, index],
        )

        new_x = (
            operators[:, 0, 0] * x
            + operators[:, 0, 1] * y
        )

        new_y = (
            operators[:, 1, 0] * x
            + operators[:, 1, 1] * y
        )

        x = new_x
        y = new_y

    probabilities = (
        x * x + y * y
    )

    require(
        np.all(
            np.isfinite(probabilities)
        ),
        "Neispravna istorijska kvantna verovatnoca."
    )

    return probabilities


# ================================================================
# NEGATIVE LOG LIKELIHOOD
# ================================================================

def evaluate_losses(
    levels,
    targets,
    parameters,
):

    require(
        levels.shape == targets.shape,
        "Neispravne dimenzije istorijskih prelaza."
    )

    table_zero, table_one = (
        instrument_table(
            parameters
        )
    )

    count = len(levels)

    losses = np.empty(
        count,
        dtype=np.float64,
    )

    for start in range(
        0,
        count,
        EVALUATION_BATCH,
    ):

        end = min(
            start + EVALUATION_BATCH,
            count,
        )

        batch_levels = (
            levels[start:end]
        )

        batch_targets = (
            targets[start:end]
        )

        zero = table_zero[
            batch_levels
        ]

        one = table_one[
            batch_levels
        ]

        normalizer = (
            density_normalization_batch(
                zero,
                one,
                INITIAL_MEMORY,
                K,
            )
        )

        observed = (
            observed_probability_batch(
                zero,
                one,
                INITIAL_MEMORY,
                batch_targets,
            )
        )

        require(
            np.all(
                observed
                <= normalizer + ATOL
            ),
            "Istorijska verovatnoca je veca od mase sektora."
        )

        current = np.full(
            end - start,
            math.inf,
            dtype=np.float64,
        )

        positive = observed > 0.0

        current[positive] = (
            np.log(
                normalizer[positive]
            )
            - np.log(
                observed[positive]
            )
        )

        losses[start:end] = (
            current
        )

    return losses


# ================================================================
# HRONOLOSKA PODELA
# ================================================================

def chronological_split(
    transition_count,
):

    train_end = int(
        transition_count
        * TRAIN_RATIO
    )

    validation_end = int(
        transition_count
        * (
            TRAIN_RATIO
            + VALID_RATIO
        )
    )

    require(
        0 < train_end
        < validation_end
        < transition_count,
        "Neispravna hronoloska podela."
    )

    return (
        train_end,
        validation_end,
    )


# ================================================================
# UCENJE PARAMETARA KVANTNOG KOLA
# ================================================================

def build_loss_table(
    history,
    indicators,
    end,
):

    levels = history.levels[
        :end
    ]

    targets = indicators[
        1:end + 1
    ]

    require(
        len(levels) == len(targets),
        "Pogresno poravnanje istorijskih prelaza."
    )

    table = {}

    for parameters in QUANTUM_GRID:

        table[parameters] = (
            evaluate_losses(
                levels,
                targets,
                parameters,
            )
        )

    return table


def choose_parameters(
    table,
    end,
):

    best_parameters = None
    best_nll = math.inf

    for parameters, losses in table.items():

        require(
            0 < end <= len(losses),
            "Neispravan interval treninga."
        )

        nll = float(
            np.mean(
                losses[:end]
            )
        )

        if nll < best_nll:

            best_nll = nll
            best_parameters = parameters

    require(
        best_parameters is not None,
        "Ucenje kvantnih parametara nije uspelo."
    )

    return (
        best_parameters,
        best_nll,
    )


# ================================================================
# IZBOR MEMORIJE ROTACIJE
# ================================================================

def select_rotation_decay(
    indicators,
    train_end,
    validation_end,
):

    best_decay = None
    best_validation = math.inf

    available = indicators[
        :validation_end + 1
    ]

    for decay in ROTATION_DECAYS:

        history = build_rotation_history(
            available,
            decay,
        )

        table = build_loss_table(
            history,
            available,
            validation_end,
        )

        parameters, train_nll = (
            choose_parameters(
                table,
                train_end,
            )
        )

        validation_nll = float(
            np.mean(
                table[parameters][
                    train_end:validation_end
                ]
            )
        )

        if DETAILS:

            print(
                f"DECAY {decay:.3f} | "
                f"COUPLING {parameters.coupling:.3f} | "
                f"CONTRAST {parameters.contrast:.3f} | "
                f"TRAIN {train_nll:.8f} | "
                f"VAL {validation_nll:.8f}"
            )

        if validation_nll < best_validation:

            best_validation = (
                validation_nll
            )

            best_decay = decay

        del table
        del history

    require(
        best_decay is not None,
        "Nije izabrana memorija rotacije."
    )

    return (
        best_decay,
        best_validation,
    )


# ================================================================
# NEZAVISNI TEST I ZAVRSNO UCENJE
# ================================================================

def evaluate_and_refit(
    history,
    indicators,
    validation_end,
):

    transition_count = (
        len(indicators) - 1
    )

    table = build_loss_table(
        history,
        indicators,
        transition_count,
    )

    # Izbor parametara bez test rezultata.

    test_parameters, _ = (
        choose_parameters(
            table,
            validation_end,
        )
    )

    test_nll = float(
        np.mean(
            table[test_parameters][
                validation_end:
            ]
        )
    )

    # Zavrsno ucenje na svim prelazima.

    final_parameters, final_nll = (
        choose_parameters(
            table,
            transition_count,
        )
    )

    return (
        final_parameters,
        test_nll,
        final_nll,
    )


# ================================================================
# NEXT KVANTNA RASPODELA
# ================================================================

def build_next_distribution(
    history,
    parameters,
):

    final_levels = (
        history.levels[-1].copy()
    )

    zero, one = (
        direct_next_instruments(
            final_levels,
            parameters,
        )
    )

    normalizer = float(
        density_normalization_batch(
            zero[None, :, :, :],
            one[None, :, :, :],
            INITIAL_MEMORY,
            K,
        )[0]
    )

    return QuantumDistribution(
        zero=zero,
        one=one,
        initial=INITIAL_MEMORY.copy(),
        normalizer=normalizer,
        levels=final_levels,
    )


# ================================================================
# EGZAKTNI GLOBALNI MAP
# ================================================================

"""
Prostor od 39 odluka delimo na dva dela:

19 levih odluka
20 desnih odluka

Za svaki levi podskup L racunamo
nenormalizovano kvantno stanje:

v_L = A_L psi_0

Za svaki desni podskup R racunamo:

M_R = A_R^T A_R

Verovatnoca kompletne kombinacije:

w(L,R) = v_L^T M_R v_L

Za v_L = (x,y):

w(L,R) =
    x^2 M00
    + 2xy M01
    + y^2 M11

Uparuju se samo podskupovi za koje vazi:

|L| + |R| = 7

Svaka kombinacija se ispituje tacno jednom.

Ne cuvamo svih 15.380.937 kombinacija
istovremeno u memoriji.
"""


@lru_cache(maxsize=None)
def subset_masks(
    size,
    count,
):

    if count < 0 or count > size:

        return np.empty(
            0,
            dtype=np.uint64,
        )

    masks = np.fromiter(

        (
            sum(
                1 << position
                for position in subset
            )

            for subset in itertools.combinations(
                range(size),
                count,
            )
        ),

        dtype=np.uint64,

        count=math.comb(
            size,
            count,
        ),

    )

    return masks


def mask_selected(
    masks,
    position,
):

    return (
        (
            masks
            >> np.uint64(position)
        )
        & np.uint64(1)
    ).astype(
        np.bool_
    )


def masks_valid_internal(
    masks,
    max_run,
):

    overlap = masks.copy()

    for shift in range(
        1,
        max_run + 1,
    ):

        overlap &= (
            masks
            >> np.uint64(shift)
        )

    return overlap == 0


def leading_runs(
    masks,
    size,
):

    runs = np.zeros(
        len(masks),
        dtype=np.int8,
    )

    active = np.ones(
        len(masks),
        dtype=np.bool_,
    )

    for position in range(
        min(size, K)
    ):

        active &= mask_selected(
            masks,
            position,
        )

        runs += active.astype(
            np.int8
        )

    return runs


def trailing_runs(
    masks,
    size,
):

    runs = np.zeros(
        len(masks),
        dtype=np.int8,
    )

    active = np.ones(
        len(masks),
        dtype=np.bool_,
    )

    for offset in range(
        min(size, K)
    ):

        position = (
            size - 1 - offset
        )

        active &= mask_selected(
            masks,
            position,
        )

        runs += active.astype(
            np.int8
        )

    return runs


# ================================================================
# LEVI KVANTNI PREFIKSI
# ================================================================

def left_quantum_features(
    zero,
    one,
    initial,
    masks,
):

    size = len(zero)

    x = np.full(
        len(masks),
        initial[0],
        dtype=np.float64,
    )

    y = np.full(
        len(masks),
        initial[1],
        dtype=np.float64,
    )

    for position in range(size):

        selected = mask_selected(
            masks,
            position,
        )

        a = np.where(
            selected,
            one[position, 0, 0],
            zero[position, 0, 0],
        )

        b = np.where(
            selected,
            one[position, 0, 1],
            zero[position, 0, 1],
        )

        c = np.where(
            selected,
            one[position, 1, 0],
            zero[position, 1, 0],
        )

        d = np.where(
            selected,
            one[position, 1, 1],
            zero[position, 1, 1],
        )

        new_x = a * x + b * y
        new_y = c * x + d * y

        x = new_x
        y = new_y

    return np.column_stack(
        (
            x * x,
            2.0 * x * y,
            y * y,
        )
    )


# ================================================================
# DESNI KVANTNI SUFIKSI
# ================================================================

def right_quantum_features(
    zero,
    one,
    masks,
):

    size = len(zero)

    # Pocetni operator identiteta.

    p = np.ones(
        len(masks),
        dtype=np.float64,
    )

    q = np.zeros(
        len(masks),
        dtype=np.float64,
    )

    r = np.zeros(
        len(masks),
        dtype=np.float64,
    )

    s = np.ones(
        len(masks),
        dtype=np.float64,
    )

    for position in range(size):

        selected = mask_selected(
            masks,
            position,
        )

        a = np.where(
            selected,
            one[position, 0, 0],
            zero[position, 0, 0],
        )

        b = np.where(
            selected,
            one[position, 0, 1],
            zero[position, 0, 1],
        )

        c = np.where(
            selected,
            one[position, 1, 0],
            zero[position, 1, 0],
        )

        d = np.where(
            selected,
            one[position, 1, 1],
            zero[position, 1, 1],
        )

        new_p = a * p + b * r
        new_q = a * q + b * s

        new_r = c * p + d * r
        new_s = c * q + d * s

        p = new_p
        q = new_q
        r = new_r
        s = new_s

    # M = A^T A

    m00 = p * p + r * r
    m01 = p * q + r * s
    m11 = q * q + s * s

    return np.column_stack(
        (
            m00,
            m01,
            m11,
        )
    )


# ================================================================
# DEKODIRANJE BIT MASKI
# ================================================================

def decode_masks(
    left_mask,
    right_mask,
    left_size,
    right_size,
):

    numbers = []

    left_mask = int(left_mask)
    right_mask = int(right_mask)

    for position in range(
        left_size
    ):

        if (
            left_mask
            & (1 << position)
        ):

            numbers.append(
                position + 1
            )

    for position in range(
        right_size
    ):

        if (
            right_mask
            & (1 << position)
        ):

            numbers.append(
                left_size
                + position
                + 1
            )

    return tuple(numbers)


# ================================================================
# BLOKOVSKA PRETRAGA CELOG PROSTORA
# ================================================================

def exact_global_map(
    distribution,
    left_size=LEFT_SIZE,
    count=K,
    max_run=MAX_RUN,
):

    zero = distribution.zero
    one = distribution.one

    size = len(zero)

    right_size = (
        size - left_size
    )

    require(
        0 < left_size < size,
        "Neispravna podela prostora."
    )

    checked = 0
    total_mass = 0.0

    best_score = -math.inf
    best_combination = None

    for left_count in range(
        count + 1
    ):

        right_count = (
            count - left_count
        )

        if left_count > left_size:
            continue

        if right_count > right_size:
            continue

        left_masks = subset_masks(
            left_size,
            left_count,
        )

        right_masks = subset_masks(
            right_size,
            right_count,
        )

        if len(left_masks) == 0:
            continue

        if len(right_masks) == 0:
            continue

        left_features = (
            left_quantum_features(
                zero[:left_size],
                one[:left_size],
                distribution.initial,
                left_masks,
            )
        )

        right_features = (
            right_quantum_features(
                zero[left_size:],
                one[left_size:],
                right_masks,
            )
        )

        left_valid = (
            masks_valid_internal(
                left_masks,
                max_run,
            )
        )

        right_valid = (
            masks_valid_internal(
                right_masks,
                max_run,
            )
        )

        left_runs = trailing_runs(
            left_masks,
            left_size,
        )

        right_runs = leading_runs(
            right_masks,
            right_size,
        )

        checked += (
            len(left_masks)
            * len(right_masks)
        )

        # Ogranicenje velicine privremene matrice.

        block_size = min(
            MAP_MATRIX_BLOCK,
            max(
                1,
                500000 // len(right_masks),
            ),
        )

        for start in range(
            0,
            len(left_masks),
            block_size,
        ):

            end = min(
                start + block_size,
                len(left_masks),
            )

            block = left_features[
                start:end
            ]

            # Egzaktna kontrakcija leve memorije
            # i desnog kvantnog operatora.

            scores = (
                block[:, 0, None]
                * right_features[None, :, 0]
                + block[:, 1, None]
                * right_features[None, :, 1]
                + block[:, 2, None]
                * right_features[None, :, 2]
            )

            require(
                np.min(scores) >= -1.0e-14,
                "Negativna kvantna verovatnoca."
            )

            # Uklanjanje iskljucivo numerickih
            # negativnih vrednosti bliskih nuli.

            np.maximum(
                scores,
                0.0,
                out=scores,
            )

            # Normalizacija obuhvata sve kombinacije.

            total_mass += float(
                np.sum(
                    scores,
                    dtype=np.float64,
                )
            )

            # Dozvoljeni NEXT prostor.

            invalid = (
                (
                    ~left_valid[
                        start:end,
                        None,
                    ]
                )
                | (
                    ~right_valid[
                        None,
                        :,
                    ]
                )
                | (
                    left_runs[
                        start:end,
                        None,
                    ]
                    + right_runs[
                        None,
                        :,
                    ]
                    > max_run
                )
            )

            scores[invalid] = -np.inf

            flat_index = int(
                np.argmax(scores)
            )

            row, column = (
                np.unravel_index(
                    flat_index,
                    scores.shape,
                )
            )

            score = float(
                scores[row, column]
            )

            if not np.isfinite(score):
                continue

            if score < best_score:
                continue

            combination = decode_masks(
                left_masks[
                    start + row
                ],
                right_masks[column],
                left_size,
                right_size,
            )

            if (
                score > best_score
                or (
                    score == best_score
                    and (
                        best_combination is None
                        or combination < best_combination
                    )
                )
            ):

                best_score = score

                best_combination = (
                    combination
                )

    expected_count = math.comb(
        size,
        count,
    )

    require(
        checked == expected_count,
        "Nisu pregledane sve kombinacije."
    )

    require(
        best_combination is not None,
        "Globalni MAP nema resenje."
    )

    require(
        math.isclose(
            total_mass,
            distribution.normalizer,
            rel_tol=1.0e-8,
            abs_tol=1.0e-12,
        ),
        "Enumeracija i matrica gustine nisu saglasne."
    )

    selected = np.zeros(
        size,
        dtype=np.bool_,
    )

    selected[
        np.asarray(
            best_combination,
            dtype=np.int64,
        ) - 1
    ] = True

    reference = raw_probability(
        zero,
        one,
        distribution.initial,
        selected,
    )

    require(
        math.isclose(
            reference,
            best_score,
            rel_tol=1.0e-8,
            abs_tol=1.0e-18,
        ),
        "Direktni kvantni rezultat i MAP nisu saglasni."
    )

    probability = (
        best_score
        / distribution.normalizer
    )

    require(
        probability > 0.0
        and probability <= 1.0 + ATOL,
        "Neispravna NEXT verovatnoca."
    )

    require(
        maximum_run(best_combination)
        <= max_run,
        "Globalni MAP ima nedozvoljen niz."
    )

    if size == N and count == K:

        verify_combination(
            best_combination
        )

    return Prediction(
        combination=best_combination,
        probability=probability,
        score=best_score,
        checked=checked,
        enumerated_mass=total_mass,
    )


# ================================================================
# INTERNA PROVERA ANTISIMETRIJE I SMERA
# ================================================================

def check_rotation_geometry():

    coordinates = np.arange(
        1,
        N + 1,
        dtype=np.float64,
    )

    previous = np.sin(
        coordinates * 0.713
    )

    current = np.cos(
        coordinates * 0.419
    )

    previous /= np.linalg.norm(
        previous
    )

    current /= np.linalg.norm(
        current
    )

    forward = rotation_generator(
        previous,
        current,
    )

    backward = rotation_generator(
        current,
        previous,
    )

    require(
        np.allclose(
            forward.T,
            -forward,
            atol=ATOL,
            rtol=0.0,
        ),
        "Generator nije antisimetrican."
    )

    require(
        np.allclose(
            backward,
            -forward,
            atol=ATOL,
            rtol=0.0,
        ),
        "Promena smera nije promenila generator."
    )

    velocity = (
        current - previous
    )

    coriolis = coriolis_vector(
        forward,
        velocity,
    )

    reverse_rotation = coriolis_vector(
        backward,
        velocity,
    )

    require(
        abs(
            float(
                np.dot(
                    velocity,
                    coriolis,
                )
            )
        ) < ATOL,
        "Koriolisov vektor nije ortogonalan brzini."
    )

    require(
        np.allclose(
            reverse_rotation,
            -coriolis,
            atol=ATOL,
            rtol=0.0,
        ),
        "Obrnuta rotacija nije promenila smer polja."
    )

    zero_rotation = np.zeros(
        (N, N),
        dtype=np.float64,
    )

    require(
        np.allclose(
            coriolis_vector(
                zero_rotation,
                velocity,
            ),
            0.0,
            atol=ATOL,
        ),
        "Nulta rotacija daje nenulto polje."
    )


# ================================================================
# INTERNA PROVERA QISKIT INSTRUMENTA
# ================================================================

def check_quantum_instruments():

    levels = np.asarray(
        [
            0,
            8,
            16,
            LEVEL_RADIUS,
            48,
            56,
            64,
        ],
        dtype=np.int16,
    )

    for parameters in QUANTUM_GRID:

        zero, one = (
            direct_next_instruments(
                levels,
                parameters,
            )
        )

        for index in range(
            len(levels)
        ):

            completeness = (
                zero[index].T
                @ zero[index]
                + one[index].T
                @ one[index]
            )

            require(
                np.allclose(
                    completeness,
                    np.eye(2),
                    atol=ATOL,
                    rtol=0.0,
                ),
                "Interna Qiskit provera nije uspela."
            )


# ================================================================
# INTERNA PROVERA NORMALIZACIJE I GLOBALNOG MAP
# ================================================================

def check_exact_distribution():

    size = 12
    count = 5
    left_size = 6
    max_run = 3

    parameters = QuantumParameters(
        coupling=0.60,
        contrast=0.150,
    )

    levels = np.asarray(
        [
            2,
            12,
            55,
            31,
            48,
            7,
            62,
            21,
            15,
            37,
            51,
            26,
        ],
        dtype=np.int16,
    )

    zero, one = direct_next_instruments(
        levels,
        parameters,
    )

    normalizer = float(
        density_normalization_batch(
            zero[None, :, :, :],
            one[None, :, :, :],
            INITIAL_MEMORY,
            count,
        )[0]
    )

    brute_mass = 0.0
    brute_maximum = -math.inf

    for subset in itertools.combinations(
        range(size),
        count,
    ):

        indicators = np.zeros(
            size,
            dtype=np.bool_,
        )

        indicators[
            list(subset)
        ] = True

        score = raw_probability(
            zero,
            one,
            INITIAL_MEMORY,
            indicators,
        )

        brute_mass += score

        combination = tuple(
            number + 1
            for number in subset
        )

        if (
            maximum_run(combination)
            <= max_run
        ):

            brute_maximum = max(
                brute_maximum,
                score,
            )

    require(
        math.isclose(
            normalizer,
            brute_mass,
            rel_tol=1.0e-9,
            abs_tol=1.0e-12,
        ),
        "Normalizacija matrice gustine nije egzaktna."
    )

    distribution = QuantumDistribution(
        zero=zero,
        one=one,
        initial=INITIAL_MEMORY.copy(),
        normalizer=normalizer,
        levels=levels,
    )

    prediction = exact_global_map(
        distribution,
        left_size=left_size,
        count=count,
        max_run=max_run,
    )

    require(
        math.isclose(
            prediction.score,
            brute_maximum,
            rel_tol=1.0e-9,
            abs_tol=1.0e-14,
        ),
        "Globalni MAP nije jednak potpunoj pretrazi."
    )


# ================================================================
# INTERNA PROVERA SVIH SEKTORA
# ================================================================

def check_total_quantum_probability():

    size = 8

    levels = np.asarray(
        [
            0,
            10,
            20,
            30,
            40,
            50,
            60,
            64,
        ],
        dtype=np.int16,
    )

    parameters = QuantumParameters(
        coupling=-0.60,
        contrast=0.075,
    )

    zero, one = direct_next_instruments(
        levels,
        parameters,
    )

    total = 0.0

    for count in range(
        size + 1
    ):

        mass = float(
            density_normalization_batch(
                zero[None, :, :, :],
                one[None, :, :, :],
                INITIAL_MEMORY,
                count,
            )[0]
        )

        total += mass

    require(
        abs(total - 1.0) < ATOL,
        "Ukupna kvantna verovatnoca nije jedan."
    )


# ================================================================
# INTERNA PROVERA HRONOLOGIJE
# ================================================================

def check_chronology():

    draws = np.asarray(
        [
            [1, 5, 9, 14, 21, 26, 39],
            [2, 6, 10, 15, 22, 27, 38],
            [3, 7, 11, 16, 23, 28, 37],
            [4, 8, 12, 17, 24, 29, 36],
            [5, 9, 13, 18, 25, 30, 35],
        ],
        dtype=np.int64,
    )

    indicators = make_indicators(
        draws
    )

    for decay in ROTATION_DECAYS:

        complete = (
            build_rotation_history(
                indicators,
                decay,
            )
        )

        for end in range(
            1,
            len(indicators) + 1,
        ):

            prefix = (
                build_rotation_history(
                    indicators[:end],
                    decay,
                )
            )

            require(
                np.array_equal(
                    prefix.levels,
                    complete.levels[:end],
                ),
                "Buduca kola menjaju ranije polje rotacije."
            )


# ================================================================
# INTERNA PROVERA GRUPNIH VEROVATNOCA
# ================================================================

def check_batch_probability():

    parameters = QuantumParameters(
        coupling=0.20,
        contrast=0.075,
    )

    levels = np.asarray(
        [
            8,
            11,
            24,
            39,
            48,
            2,
            51,
            17,
            62,
        ],
        dtype=np.int16,
    )

    zero, one = direct_next_instruments(
        levels,
        parameters,
    )

    indicators = np.asarray(
        [
            True,
            False,
            True,
            False,
            False,
            True,
            False,
            True,
            False,
        ],
        dtype=np.bool_,
    )

    direct = raw_probability(
        zero,
        one,
        INITIAL_MEMORY,
        indicators,
    )

    batch = float(
        observed_probability_batch(
            zero[None, :, :, :],
            one[None, :, :, :],
            INITIAL_MEMORY,
            indicators[None, :],
        )[0]
    )

    require(
        math.isclose(
            direct,
            batch,
            rel_tol=1.0e-10,
            abs_tol=1.0e-15,
        ),
        "Grupna i direktna verovatnoca nisu saglasne."
    )


# ================================================================
# INTERNE PROVERE
# ================================================================

def run_internal_checks():

    check_rotation_geometry()

    check_quantum_instruments()

    check_total_quantum_probability()

    check_batch_probability()

    check_exact_distribution()

    check_chronology()

    if DETAILS:

        print(
            "INTERNE PROVERE | OK"
        )


# ================================================================
# OBRADA JEDNOG CSV FAJLA
# ================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    indicators = make_indicators(
        draws
    )

    transition_count = (
        len(draws) - 1
    )

    train_end, validation_end = (
        chronological_split(
            transition_count
        )
    )

    # ------------------------------------------------------------
    # 1. Hronoloska validacija rotacione memorije.
    # ------------------------------------------------------------

    decay, validation_nll = (
        select_rotation_decay(
            indicators,
            train_end,
            validation_end,
        )
    )

    # ------------------------------------------------------------
    # 2. Rotaciona istorija svih poznatih kola.
    # ------------------------------------------------------------

    history = build_rotation_history(
        indicators,
        decay,
    )

    # ------------------------------------------------------------
    # 3. Nezavisni test i zavrsno ucenje.
    # ------------------------------------------------------------

    (
        final_parameters,
        test_nll,
        final_nll,
    ) = evaluate_and_refit(
        history,
        indicators,
        validation_end,
    )

    require(
        len(history.levels) - 1
        == transition_count,
        "Nisu ukljuceni svi istorijski prelazi."
    )

    # ------------------------------------------------------------
    # 4. Direktna Qiskit NEXT predikcija.
    # ------------------------------------------------------------

    distribution = (
        build_next_distribution(
            history,
            final_parameters,
        )
    )

    # ------------------------------------------------------------
    # 5. Egzaktna pretraga svih sedmorki.
    # ------------------------------------------------------------

    prediction = exact_global_map(
        distribution
    )

    require(
        prediction.checked
        == TOTAL_COMBINATIONS,
        "Nisu obradjene sve sedmorke."
    )

    if DETAILS:

        print(
            f"ISTORIJA    | {len(draws)}"
        )

        print(
            f"PRELAZI     | {transition_count}"
        )

        print(
            f"DECAY       | {decay:.6f}"
        )

        print(
            f"COUPLING    | {final_parameters.coupling:.6f}"
        )

        print(
            f"CONTRAST    | {final_parameters.contrast:.6f}"
        )

        print(
            f"FINAL NLL   | {final_nll:.8f}"
        )

        print(
            f"OMEGA NORM  | "
            f"{np.linalg.norm(history.final_generator):.10f}"
        )

        print(
            f"VELOCITY    | "
            f"{np.linalg.norm(history.final_velocity):.10f}"
        )

        print(
            f"CORIOLIS    | "
            f"{np.linalg.norm(history.final_coriolis):.10f}"
        )

        print(
            f"DENSITY Z   | {distribution.normalizer:.12f}"
        )

        print(
            f"ENUM Z      | {prediction.enumerated_mass:.12f}"
        )

        print(
            f"CHECKED     | {prediction.checked}"
        )

        print(
            f"P(NEXT)     | {prediction.probability:.12e}"
        )

    return Result(
        path=path,
        decay=decay,
        parameters=final_parameters,
        validation_nll=validation_nll,
        test_nll=test_nll,
        prediction=prediction,
        distribution=distribution,
        history_size=len(draws),
    )


# ================================================================
# PROVERA ISTIH NEXT REZULTATA
# ================================================================

def check_identical_predictions(results):

    for first, second in itertools.combinations(
        results,
        2,
    ):

        if (
            first.prediction.combination
            != second.prediction.combination
        ):

            continue

        distribution_a = (
            first.distribution
        )

        distribution_b = (
            second.distribution
        )

        same_zero = np.allclose(
            distribution_a.zero,
            distribution_b.zero,
            atol=1.0e-11,
            rtol=0.0,
        )

        same_one = np.allclose(
            distribution_a.one,
            distribution_b.one,
            atol=1.0e-11,
            rtol=0.0,
        )

        different_levels = int(
            np.count_nonzero(
                distribution_a.levels
                != distribution_b.levels
            )
        )

        print()

        print(
            "PROVERA ISTOG NEXT REZULTATA"
        )

        print(
            first.path.name
        )

        print(
            second.path.name
        )

        if same_zero and same_one:

            print(
                "UPOZORENJE | Jednaki kvantni instrumenti."
            )

            print(
                "Proveriti ulaze i mogucu degeneraciju."
            )

        else:

            print(
                "Razliciti kvantni instrumenti daju isti MAP."
            )

        print(
            f"RAZLICITE KONTROLE | "
            f"{different_levels} / {N}"
        )

        if DETAILS:

            print(
                f"ISTORIJA A | {first.history_size}"
            )

            print(
                f"ISTORIJA B | {second.history_size}"
            )


# ================================================================
# ISPIS
# ================================================================

def print_header():

    print("=" * 66)

    print(
        "Quantum Coriolis Effect V1"
    )

    print(
        "Antisymmetric Rotation | Coriolis Coupling"
    )

    print(
        "Qiskit Quantum Memory | Exact Density Normalization"
    )

    print(
        "15.380.937 Combinations | Exact Global MAP"
    )

    print("=" * 66)


def print_result(result):

    print()

    print(
        result.path.name
    )

    print(
        f"VALIDACIJA | NLL "
        f"{result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL "
        f"{result.test_nll:.8f}"
    )

    print(
        f"NEXT       | "
        f"{format_combination(result.prediction.combination)}"
    )


# ================================================================
# MAIN
# ================================================================

def main():

    print_header()

    if INTERNAL_CHECKS:

        run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    check_identical_predictions(
        results
    )

    print()

    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Coriolis Effect V1
Antisymmetric Rotation | Coriolis Coupling
Qiskit Quantum Memory | Exact Density Normalization
15.380.937 Combinations | Exact Global MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.54844591
TEST       | NLL 16.54932408
NEXT       | 05 13 14 19 20 22 23

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.54957238
TEST       | NLL 16.55972617
NEXT       | 01 03 04 05 07 12 13

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.54764372
TEST       | NLL 16.55484256
NEXT       | 01 03 04 11 13 14 15

==================================================================
"""



"""
Promena pravca evolucije u rotirajućem referentnom sistemu.

Za NEXT: 
- Quantum Rotating Frame — promenljivi referentni sistem istorijskih kola.
- Angular Velocity — procenu brzine promene kvantnog stanja.
- Coriolis Coupling — antisimetrično sprezanje koje razlikuje smer istorijskih prelaza.
- Quantum Interference — zajedničko delovanje rotacije i prethodnog stanja.
- NEXT — globalni maksimum zajedničke raspodele sedam brojeva.
Posebnost modela je osetljivost na smer promena kroz istoriju.

Smer istorijskih prelaza direktno menja Qiskit amplitude za NEXT.


- Antisimetrični operator rotacije iz istorijskih prelaza.
- Koriolisovo sprezanje brzine i rotacije.
- Qiskit sa memorijskim i izlaznim kubitom.
- Kvantna sekvencijalna raspodela sedam brojeva.
- Egzaktna normalizacija preko matrica gustine.
- Globalni MAP kroz svih 15.380.937 kombinacija.

Bez klasičnog ML modela. 
Ovo je matematička adaptacija Koriolisovog efekta za NEXT. 
Klasična numerika računa istorijsko polje rotacije, optimizuje parametre kvantnog kola i dekodira amplitude.


Provereno: antisimetrija generatora, ortogonalnost Koriolisovog vektora, Qiskit raspored kubita, normalizacija preko matrica gustine, hronološki indeksi i globalni MAP.

Program je prilagođen blokovskoj obradi na M1 sa 16 GB RAM-a. 
"""
