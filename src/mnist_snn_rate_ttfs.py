#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MNIST -> rate/TTFS spikes -> conductance-based E/I LIF network.

The encoders, decoders, IDX reader and LIF updates are implemented explicitly.
No Brian/Brian2, BindsNET, snnTorch, torchvision or pretrained encoder is used.

The image reconstruction is decoded from the 784 input-neuron spike trains.
The E/I network is simulated separately and its output is shown as a raster plot.
Because the E/I connections are random and no learning is performed, its output
spikes do not have a meaningful pixel-to-image mapping.
"""

from __future__ import annotations

import argparse
import gzip
import struct
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# 1. MNIST IDX files: manual reader (supports both .gz and uncompressed files)
# -----------------------------------------------------------------------------

def _read_bytes(path: Path) -> bytes:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as file:
            return file.read()
    with path.open("rb") as file:
        return file.read()


def _find_idx_file(data_dir: Path, basename: str) -> Path:
    candidates = [data_dir / basename, data_dir / (basename + ".gz")]
    # Also support the common MNIST/raw directory layout.
    candidates.extend([data_dir / "raw" / basename,
                       data_dir / "raw" / (basename + ".gz")])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    names = " or ".join(str(x) for x in candidates[:2])
    raise FileNotFoundError(
        f"MNIST file not found. Expected {names}. Download the four original "
        "MNIST IDX files and place them in --data-dir."
    )


def load_mnist(data_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    if split == "train":
        image_name = "train-images-idx3-ubyte"
        label_name = "train-labels-idx1-ubyte"
    else:
        image_name = "t10k-images-idx3-ubyte"
        label_name = "t10k-labels-idx1-ubyte"

    image_path = _find_idx_file(data_dir, image_name)
    label_path = _find_idx_file(data_dir, label_name)
    image_data = _read_bytes(image_path)
    label_data = _read_bytes(label_path)

    if len(image_data) < 16 or len(label_data) < 8:
        raise ValueError("MNIST IDX file is shorter than its header.")

    image_magic, image_count, rows, cols = struct.unpack(">IIII", image_data[:16])
    label_magic, label_count = struct.unpack(">II", label_data[:8])
    if image_magic != 2051:
        raise ValueError(f"Invalid image IDX magic number: {image_magic}")
    if label_magic != 2049:
        raise ValueError(f"Invalid label IDX magic number: {label_magic}")
    if image_count != label_count:
        raise ValueError("MNIST image count and label count do not match.")

    expected_image_bytes = image_count * rows * cols
    expected_label_bytes = label_count
    if len(image_data) - 16 != expected_image_bytes:
        raise ValueError("MNIST image file size does not match its IDX header.")
    if len(label_data) - 8 != expected_label_bytes:
        raise ValueError("MNIST label file size does not match its IDX header.")
    if rows != 28 or cols != 28:
        raise ValueError(f"Expected 28x28 MNIST images, received {rows}x{cols}.")

    images = np.frombuffer(image_data, dtype=np.uint8, offset=16)
    images = images.copy().reshape(image_count, rows, cols)
    labels = np.frombuffer(label_data, dtype=np.uint8, offset=8).copy()
    return images, labels


# -----------------------------------------------------------------------------
# 2. Hand-written spike encoders and decoders
# -----------------------------------------------------------------------------

def encode_rate(image: np.ndarray,
                n_steps: int,
                dt_seconds: float,
                max_rate_hz: float,
                rng: np.random.Generator) -> np.ndarray:
    """Discrete-time Bernoulli rate coding. Output shape: [time, 784]."""
    pixels = image.astype(np.float64).reshape(-1) / 255.0
    pixel_rates = pixels * max_rate_hz
    probabilities = pixel_rates * dt_seconds
    if np.any(probabilities > 1.0):
        raise ValueError("max_rate_hz * dt must not exceed 1 for this Bernoulli sampler.")

    spikes = np.zeros((n_steps, pixels.size), dtype=np.uint8)
    for time_index in range(n_steps):
        random_values = rng.random(pixels.size)
        spikes[time_index, :] = (random_values < probabilities).astype(np.uint8)
    return spikes


def encode_ttfs(image: np.ndarray, n_steps: int) -> np.ndarray:
    """One spike per non-zero pixel; brighter pixels fire earlier."""
    pixels = image.astype(np.float64).reshape(-1) / 255.0
    spikes = np.zeros((n_steps, pixels.size), dtype=np.uint8)
    last_step = n_steps - 1

    for pixel_index in range(pixels.size):
        intensity = pixels[pixel_index]
        if intensity > 0.0:
            latency_index = int(round((1.0 - intensity) * last_step))
            if latency_index < 0:
                latency_index = 0
            if latency_index > last_step:
                latency_index = last_step
            spikes[latency_index, pixel_index] = 1
    return spikes


def decode_rate(spikes: np.ndarray,
                duration_seconds: float,
                max_rate_hz: float) -> np.ndarray:
    """Estimate pixel intensity from observed spike count / presentation time."""
    spike_counts = np.sum(spikes, axis=0, dtype=np.float64)
    estimated_rates = spike_counts / duration_seconds
    reconstructed_pixels = estimated_rates / max_rate_hz
    reconstructed_pixels = np.clip(reconstructed_pixels, 0.0, 1.0)
    return reconstructed_pixels.reshape(28, 28)


def decode_ttfs(spikes: np.ndarray) -> np.ndarray:
    """Invert the first-spike latency rule used by encode_ttfs()."""
    n_steps = spikes.shape[0]
    last_step = n_steps - 1
    reconstructed_pixels = np.zeros(spikes.shape[1], dtype=np.float64)

    for pixel_index in range(spikes.shape[1]):
        found = False
        first_spike = 0
        for time_index in range(n_steps):
            if spikes[time_index, pixel_index] != 0:
                first_spike = time_index
                found = True
                break
        if found:
            if last_step > 0:
                reconstructed_pixels[pixel_index] = 1.0 - (first_spike / last_step)
            else:
                reconstructed_pixels[pixel_index] = 1.0

    reconstructed_pixels = np.clip(reconstructed_pixels, 0.0, 1.0)
    return reconstructed_pixels.reshape(28, 28)


# -----------------------------------------------------------------------------
# 3. Parametric random E/I population and conductance-based LIF network
# -----------------------------------------------------------------------------

def create_network(n_total: int,
                   n_excitatory: int,
                   n_inhibitory: int,
                   p_ei: float,
                   p_ie: float,
                   rng: np.random.Generator) -> dict:
    """Create a random E/I population and fixed random synaptic connections.

    Inhibitory neuron identities are selected randomly from the n_total indices.
    The input layer is separate and always has 28*28 = 784 pixel neurons.
    """
    if n_total < 1 or n_excitatory < 1 or n_inhibitory < 0:
        raise ValueError("Require n_total >= 1, n_excitatory >= 1, n_inhibitory >= 0.")
    if n_total != n_excitatory + n_inhibitory:
        raise ValueError("n_total must equal n_excitatory + n_inhibitory.")
    if not (0.0 <= p_ei <= 1.0 and 0.0 <= p_ie <= 1.0):
        raise ValueError("p_ei and p_ie must be between 0 and 1.")

    # Randomly assign global neuron IDs to the inhibitory and excitatory groups.
    inhibitory_ids = rng.choice(n_total, size=n_inhibitory, replace=False)
    inhibitory_mask = np.zeros(n_total, dtype=bool)
    inhibitory_mask[inhibitory_ids] = True
    excitatory_ids = np.flatnonzero(~inhibitory_mask)

    # Random input-to-excitatory conductances. Each E-neuron column is scaled
    # to sum to 78, matching the input-weight normalization used in the source.
    input_weights = rng.random((784, n_excitatory)) + 0.01
    column_sums = np.sum(input_weights, axis=0, keepdims=True)
    input_weights = input_weights * (78.0 / column_sums)

    # Random E -> I connections (excitatory synapses).
    e_to_i_weights = np.zeros((n_excitatory, n_inhibitory), dtype=np.float64)
    if n_inhibitory > 0:
        e_to_i_mask = rng.random((n_excitatory, n_inhibitory)) < p_ei
        # Avoid isolated inhibitory cells when an E population exists.
        for inhibitory_index in range(n_inhibitory):
            if not np.any(e_to_i_mask[:, inhibitory_index]):
                random_e = int(rng.integers(0, n_excitatory))
                e_to_i_mask[random_e, inhibitory_index] = True
        e_to_i_weights = e_to_i_mask * rng.random((n_excitatory, n_inhibitory)) * 10.4

    # Random I -> E connections (inhibitory synapses).
    i_to_e_weights = np.zeros((n_inhibitory, n_excitatory), dtype=np.float64)
    if n_inhibitory > 0:
        i_to_e_mask = rng.random((n_inhibitory, n_excitatory)) < p_ie
        # Avoid excitatory cells receiving no inhibitory connection.
        for excitatory_index in range(n_excitatory):
            if not np.any(i_to_e_mask[:, excitatory_index]):
                random_i = int(rng.integers(0, n_inhibitory))
                i_to_e_mask[random_i, excitatory_index] = True
        i_to_e_weights = i_to_e_mask * rng.random((n_inhibitory, n_excitatory)) * 17.0

    return {
        "n_total": n_total,
        "n_excitatory": n_excitatory,
        "n_inhibitory": n_inhibitory,
        "excitatory_ids": excitatory_ids,
        "inhibitory_ids": inhibitory_ids,
        "input_weights": input_weights,
        "e_to_i_weights": e_to_i_weights,
        "i_to_e_weights": i_to_e_weights,
    }


def simulate_lif_network(input_spikes: np.ndarray,
                         network: dict,
                         dt_ms: float,
                         input_gain: float = 1.0) -> np.ndarray:
    """Run fixed-parameter Diehl-Cook-style conductance LIF neurons.

    Uses the paper's/source-code's membrane constants, reversal potentials,
    thresholds, reset values, refractory periods and synaptic decay constants.
    STDP and adaptive threshold updates are deliberately omitted.

    Returns a [time, n_total] binary array in randomly assigned population order.
    """
    n_steps = input_spikes.shape[0]
    n_e = network["n_excitatory"]
    n_i = network["n_inhibitory"]
    n_total = network["n_total"]
    if input_gain <= 0.0:
        raise ValueError("input_gain must be positive.")

    # Paper/source values (voltage in mV, time in ms).
    v_rest_e, v_reset_e, v_threshold_e = -65.0, -65.0, -52.0
    v_rest_i, v_reset_i, v_threshold_i = -60.0, -45.0, -40.0
    e_exc = 0.0
    e_inh_e = -100.0
    e_inh_i = -85.0
    tau_m_e, tau_m_i = 100.0, 10.0
    tau_ge, tau_gi = 1.0, 2.0
    refractory_e_ms, refractory_i_ms = 5.0, 2.0

    decay_ge = float(np.exp(-dt_ms / tau_ge))
    decay_gi = float(np.exp(-dt_ms / tau_gi))
    refractory_e_steps = int(np.ceil(refractory_e_ms / dt_ms))
    refractory_i_steps = int(np.ceil(refractory_i_ms / dt_ms))

    # Initial voltages follow the original implementation's v_rest - 40 mV.
    voltage_e = np.full(n_e, v_rest_e - 40.0, dtype=np.float64)
    voltage_i = np.full(n_i, v_rest_i - 40.0, dtype=np.float64)
    ge_e = np.zeros(n_e, dtype=np.float64)
    gi_e = np.zeros(n_e, dtype=np.float64)
    ge_i = np.zeros(n_i, dtype=np.float64)
    refractory_e = np.zeros(n_e, dtype=np.int32)
    refractory_i = np.zeros(n_i, dtype=np.int32)

    previous_e_spikes = np.zeros(n_e, dtype=np.float64)
    previous_i_spikes = np.zeros(n_i, dtype=np.float64)
    network_spikes = np.zeros((n_steps, n_total), dtype=np.uint8)

    input_weights = network["input_weights"]
    e_to_i_weights = network["e_to_i_weights"]
    i_to_e_weights = network["i_to_e_weights"]
    e_ids = network["excitatory_ids"]
    i_ids = network["inhibitory_ids"]

    for time_index in range(n_steps):
        # Exponential decay of synaptic conductances.
        ge_e *= decay_ge
        gi_e *= decay_gi
        ge_i *= decay_ge

        # Input pixels -> E, previous E spikes -> I, previous I spikes -> E.
        if np.any(input_spikes[time_index]):
            ge_e += input_gain * (input_spikes[time_index].astype(np.float64) @ input_weights)
        if n_i > 0:
            if np.any(previous_e_spikes):
                ge_i += previous_e_spikes @ e_to_i_weights
            if np.any(previous_i_spikes):
                gi_e += previous_i_spikes @ i_to_e_weights

        # Excitatory LIF update:
        # tau_m * dV/dt = (E_rest - V) + ge*(E_exc - V) + gi*(E_inh - V)
        active_e = refractory_e <= 0
        if np.any(active_e):
            v = voltage_e[active_e]
            dv = ((v_rest_e - v)
                  + ge_e[active_e] * (e_exc - v)
                  + gi_e[active_e] * (e_inh_e - v))
            voltage_e[active_e] = v + (dt_ms / tau_m_e) * dv

        current_e_spikes = np.zeros(n_e, dtype=np.float64)
        fired_e = active_e & (voltage_e >= v_threshold_e)
        current_e_spikes[fired_e] = 1.0
        voltage_e[fired_e] = v_reset_e
        refractory_e[fired_e] = refractory_e_steps
        still_refractory_e = (~active_e) & (refractory_e > 0)
        refractory_e[still_refractory_e] -= 1

        # Inhibitory LIF update. Inhibitory neurons receive E conductance.
        active_i = refractory_i <= 0
        if n_i > 0 and np.any(active_i):
            v = voltage_i[active_i]
            dv = ((v_rest_i - v)
                  + ge_i[active_i] * (e_exc - v)
                  + 0.0 * (e_inh_i - v))
            voltage_i[active_i] = v + (dt_ms / tau_m_i) * dv

        current_i_spikes = np.zeros(n_i, dtype=np.float64)
        if n_i > 0:
            fired_i = active_i & (voltage_i >= v_threshold_i)
            current_i_spikes[fired_i] = 1.0
            voltage_i[fired_i] = v_reset_i
            refractory_i[fired_i] = refractory_i_steps
            still_refractory_i = (~active_i) & (refractory_i > 0)
            refractory_i[still_refractory_i] -= 1

        # Reorder the recorded spikes by the randomly selected global IDs.
        network_spikes[time_index, e_ids] = current_e_spikes.astype(np.uint8)
        if n_i > 0:
            network_spikes[time_index, i_ids] = current_i_spikes.astype(np.uint8)

        previous_e_spikes = current_e_spikes
        previous_i_spikes = current_i_spikes

    return network_spikes


# -----------------------------------------------------------------------------
# 4. Figures and command-line interface
# -----------------------------------------------------------------------------

def save_input_figure(original: np.ndarray,
                      reconstructed: np.ndarray,
                      input_spikes: np.ndarray,
                      mode: str,
                      label: int,
                      output_path: Path,
                      dt_ms: float) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(original, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"Original (label={label})")
    axes[1].imshow(reconstructed, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"Decoded from {mode} spikes")
    axes[2].imshow(input_spikes.T, aspect="auto", interpolation="nearest",
                   origin="lower", cmap="gray_r")
    axes[2].set_title(f"Input spike raster ({mode})")
    axes[2].set_xlabel("Time step")
    axes[2].set_ylabel("Pixel neuron (0..783)")
    for axis in axes[:2]:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_network_raster(network_spikes: np.ndarray,
                        network: dict,
                        output_path: Path,
                        dt_ms: float,
                        mode: str) -> None:
    fig, axis = plt.subplots(figsize=(11, 5))
    e_ids = network["excitatory_ids"]
    i_ids = network["inhibitory_ids"]

    for neuron_id in e_ids:
        times = np.flatnonzero(network_spikes[:, neuron_id])
        if times.size:
            axis.scatter(times * dt_ms, np.full(times.size, neuron_id),
                         s=5, marker=".", color="tab:blue")

    for neuron_id in i_ids:
        times = np.flatnonzero(network_spikes[:, neuron_id])
        if times.size:
            axis.scatter(times * dt_ms, np.full(times.size, neuron_id),
                         s=9, marker="|", color="tab:red")

    axis.set_title(f"E/I LIF network spike raster ({mode})")
    axis.set_xlabel("Time (ms)")
    axis.set_ylabel("Global neuron ID (random E/I assignment)")
    if len(e_ids) > 0:
        axis.scatter([], [], s=12, marker=".", color="tab:blue", label="Excitatory")
    if len(i_ids) > 0:
        axis.scatter([], [], s=18, marker="|", color="tab:red", label="Inhibitory")
    if len(e_ids) > 0 or len(i_ids) > 0:
        axis.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MNIST rate coding and TTFS encoding/decoding with a random E/I LIF network."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("./MNIST"),
                        help="Directory containing original MNIST IDX files (plain or .gz).")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--index", type=int, default=0,
                        help="First image index in the selected split.")
    parser.add_argument("--num-images", type=int, default=1,
                        help="Number of images to process, starting at --index.")
    parser.add_argument("--duration-ms", type=float, default=350.0)
    parser.add_argument("--dt-ms", type=float, default=0.5)
    parser.add_argument("--max-rate-hz", type=float, default=63.75)
    parser.add_argument("--n-total", type=int, default=100,
                        help="Total number of E/I processing neurons (input layer excluded).")
    parser.add_argument("--n-exc", type=int, default=80,
                        help="Number of excitatory processing neurons.")
    parser.add_argument("--n-inh", type=int, default=20,
                        help="Number of inhibitory processing neurons.")
    parser.add_argument("--p-ei", type=float, default=0.10,
                        help="Probability of a random E->I connection.")
    parser.add_argument("--p-ie", type=float, default=0.90,
                        help="Probability of a random I->E connection.")
    parser.add_argument("--ttfs-input-gain", type=float, default=8.0,
                        help="Extra input conductance multiplier for single-spike TTFS events.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("./mnist_snn_output"))
    parser.add_argument("--show", action="store_true",
                        help="Display figures interactively after saving them.")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if args.num_images < 1 or args.index < 0:
        raise ValueError("--num-images must be >= 1 and --index must be >= 0.")
    if args.duration_ms <= 0.0 or args.dt_ms <= 0.0:
        raise ValueError("duration-ms and dt-ms must be positive.")
    if args.max_rate_hz <= 0.0:
        raise ValueError("max-rate-hz must be positive.")
    if args.n_total != args.n_exc + args.n_inh:
        raise ValueError("Parameter mismatch: --n-total must equal --n-exc + --n-inh.")

    ratio = args.duration_ms / args.dt_ms
    n_steps = int(round(ratio))
    if n_steps < 2:
        raise ValueError("Simulation must contain at least two time steps.")
    if not np.isclose(n_steps * args.dt_ms, args.duration_ms, atol=1e-9):
        raise ValueError("duration-ms must be an integer multiple of dt-ms.")

    images, labels = load_mnist(args.data_dir, args.split)
    stop_index = args.index + args.num_images
    if stop_index > images.shape[0]:
        raise IndexError(f"Requested image range ends at {stop_index}, but split has {images.shape[0]} images.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dt_seconds = args.dt_ms / 1000.0
    duration_seconds = args.duration_ms / 1000.0
    seed_sequence = np.random.SeedSequence(args.seed)

    print(f"MNIST split: {args.split}; images: {args.index}..{stop_index - 1}")
    print(f"Input neurons: 784 | E: {args.n_exc} | I: {args.n_inh} | E+I total: {args.n_total}")
    print(f"Simulation: {args.duration_ms:g} ms, dt={args.dt_ms:g} ms, steps={n_steps}")
    print("Inhibitory neuron IDs are selected randomly; synaptic connections are fixed random values.")

    for image_index in range(args.index, stop_index):
        # Separate random streams make encoder and network randomness explicit.
        image_seed, rate_seed, network_seed = seed_sequence.spawn(3)
        image_rng = np.random.default_rng(image_seed)
        rate_rng = np.random.default_rng(rate_seed)
        network_rng = np.random.default_rng(network_seed)

        original = images[image_index]
        label = int(labels[image_index])
        rate_spikes = encode_rate(original, n_steps, dt_seconds, args.max_rate_hz, image_rng)
        ttfs_spikes = encode_ttfs(original, n_steps)
        rate_reconstruction = decode_rate(rate_spikes, duration_seconds, args.max_rate_hz)
        ttfs_reconstruction = decode_ttfs(ttfs_spikes)

        # Use the same random E/I population and weights for both encodings.
        network = create_network(args.n_total, args.n_exc, args.n_inh,
                                 args.p_ei, args.p_ie, network_rng)
        rate_network_spikes = simulate_lif_network(rate_spikes, network, args.dt_ms, input_gain=1.0)
        # TTFS emits at most one event per active pixel, unlike rate coding's
        # repeated events. This tunable gain avoids systematically silent TTFS runs.
        ttfs_network_spikes = simulate_lif_network(
            ttfs_spikes, network, args.dt_ms, input_gain=args.ttfs_input_gain
        )

        prefix = f"{args.split}_{image_index:05d}_label_{label}"
        save_input_figure(original, rate_reconstruction, rate_spikes, "rate", label,
                          args.out_dir / f"{prefix}_rate.png", args.dt_ms)
        save_input_figure(original, ttfs_reconstruction, ttfs_spikes, "TTFS", label,
                          args.out_dir / f"{prefix}_ttfs.png", args.dt_ms)
        save_network_raster(rate_network_spikes, network,
                            args.out_dir / f"{prefix}_rate_EI_raster.png", args.dt_ms, "rate")
        save_network_raster(ttfs_network_spikes, network,
                            args.out_dir / f"{prefix}_ttfs_EI_raster.png", args.dt_ms, "TTFS")

        np.savez_compressed(
            args.out_dir / f"{prefix}_spikes.npz",
            rate_input_spikes=rate_spikes,
            ttfs_input_spikes=ttfs_spikes,
            rate_network_spikes=rate_network_spikes,
            ttfs_network_spikes=ttfs_network_spikes,
            rate_reconstruction=rate_reconstruction,
            ttfs_reconstruction=ttfs_reconstruction,
            excitatory_global_ids=network["excitatory_ids"],
            inhibitory_global_ids=network["inhibitory_ids"],
        )

        rate_mse = float(np.mean((rate_reconstruction - original.astype(np.float64) / 255.0) ** 2))
        ttfs_mse = float(np.mean((ttfs_reconstruction - original.astype(np.float64) / 255.0) ** 2))
        rate_e_count = int(np.sum(rate_network_spikes[:, network["excitatory_ids"]]))
        rate_i_count = int(np.sum(rate_network_spikes[:, network["inhibitory_ids"]]))
        ttfs_e_count = int(np.sum(ttfs_network_spikes[:, network["excitatory_ids"]]))
        ttfs_i_count = int(np.sum(ttfs_network_spikes[:, network["inhibitory_ids"]]))

        print(f"Image {image_index}, label={label}")
        print(f"  Rate reconstruction MSE: {rate_mse:.6f}; input spikes: {int(rate_spikes.sum())}")
        print(f"  TTFS reconstruction MSE: {ttfs_mse:.6f}; input spikes: {int(ttfs_spikes.sum())}")
        print(f"  Rate network spikes: E={rate_e_count}, I={rate_i_count}")
        print(f"  TTFS network spikes: E={ttfs_e_count}, I={ttfs_i_count}")

        if args.show:
            rate_image = plt.imread(args.out_dir / f"{prefix}_rate.png")
            ttfs_image = plt.imread(args.out_dir / f"{prefix}_ttfs.png")
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            axes[0].imshow(rate_image)
            axes[0].axis("off")
            axes[0].set_title("Rate")
            axes[1].imshow(ttfs_image)
            axes[1].axis("off")
            axes[1].set_title("TTFS")
            plt.show()
            plt.close(fig)

    print(f"Done. Results saved under: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
