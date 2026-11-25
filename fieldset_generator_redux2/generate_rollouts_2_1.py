#!/usr/bin/env python3
"""Generate fixed-axis sliding rollouts for configured field velocity bounds."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from mecanum_fixed_axis import (
    MecanumPhysicsParams,
    fixed_axis_braking_rollout,
    individual_wheel_braking_deceleration,
)
from velocity_polytope import (
    compute_truncated_extents,
    compute_wheel_velocity_limits,
    polytope_faces,
    sample_boundary_velocities,
)


DEFAULT_CONFIG = Path(__file__).with_name("fieldset_config.json")
MODEL_NAME = "sliding-coulomb-fixed-axis"
FILENAME_LABEL = "fixed-axis"


def load_config(path):
    """Load the rollout-relevant portions of a fieldset JSON configuration."""
    with Path(path).open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    if "robot_revision" not in config or "field_configs" not in config:
        raise ValueError("Configuration must contain robot_revision and field_configs")
    return config


def footprint_corners(footprint, x, y, yaw):
    """Return the padded, offset rectangular footprint at a world-frame pose."""
    length = float(footprint["length"])
    width = float(footprint["width"])
    padding = float(footprint.get("padding", 0.0))
    x_offset = float(footprint.get("x_offset", 0.0))
    x_front = length / 2.0 + x_offset + padding
    x_rear = -length / 2.0 + x_offset - padding
    y_left = width / 2.0 + padding
    y_right = -width / 2.0 - padding
    c = np.cos(yaw)
    s = np.sin(yaw)
    return np.array(
        [
            [x + c * x_front - s * y_left, y + s * x_front + c * y_left],
            [x + c * x_front - s * y_right, y + s * x_front + c * y_right],
            [x + c * x_rear - s * y_right, y + s * x_rear + c * y_right],
            [x + c * x_rear - s * y_left, y + s * x_rear + c * y_left],
        ],
        dtype=float,
    )


def footprint_for_field(robot_revision, field):
    """Return an appliance footprint when the field is configured with one."""
    return field.get("appliance", {}).get("footprint", robot_revision["footprint"])


def footprint_name_for_field(robot_revision, field):
    """Return the selected appliance or robot identifier for archive metadata."""
    appliance = field.get("appliance", {})
    return appliance.get("name", f"robot:{robot_revision.get('subtype', 'default')}")


def response_time(robot_revision, generator_params):
    """Return the robot delay plus the slowest configured sensor response time."""
    sensor_times = [
        sensor["sensor_type"].get("response_time", 0.0)
        for sensor in robot_revision.get("sensors", [])
    ]
    return float(generator_params.get("robot_response_time", 0.0)) + max(
        sensor_times, default=0.0
    )


def velocity_ranges_from_field(field):
    """Return the field's requested vx, vy, and yaw ranges from its JSON limits."""
    velocity = field["dynamic_limit"]["velocity"]
    ranges = tuple(
        (float(velocity["min"][axis]), float(velocity["max"][axis]))
        for axis in ("x", "y", "yaw")
    )
    if any(lower > upper for lower, upper in ranges):
        raise ValueError(f"Field '{field['name']}' has an invalid velocity range")
    return ranges


def max_wheel_velocity_from_config(robot_revision, params):
    """Convert the robot-level maximum x speed in the JSON to wheel speed."""
    max_body_x_velocity = float(robot_revision["dynamic_limit"]["velocity"]["max"]["x"])
    if max_body_x_velocity <= 0.0:
        raise ValueError("robot_revision dynamic_limit velocity max x must be positive")
    return max_body_x_velocity / params.wheel_radius


def save_rollout_data(
    output_path,
    initial_velocities,
    results,
    dt,
    delay,
    field_name,
    wheel_braking,
    footprint,
    footprint_name,
):
    """Save variable-length pose histories in the compatible version-3 schema."""
    trajectories = [trajectory for trajectory, _, _, _ in results]
    lengths = np.array([trajectory.shape[0] for trajectory in trajectories], dtype=int)
    poses = np.full((len(trajectories), lengths.max(), 3), np.nan, dtype=float)
    for index, trajectory in enumerate(trajectories):
        poses[index, : lengths[index]] = trajectory

    np.savez_compressed(
        output_path,
        format_version=3,
        model=MODEL_NAME,
        field_name=field_name,
        initial_velocities=np.asarray(initial_velocities, dtype=float),
        poses=poses,
        lengths=lengths,
        stop_times=np.asarray([stop_time for _, stop_time, _, _ in results], dtype=float),
        stopped=np.asarray([stopped for _, _, stopped, _ in results], dtype=bool),
        dt=float(dt),
        response_time=float(delay),
        wheel_braking_deceleration=float(wheel_braking),
        footprint_vertices=np.asarray([footprint_corners(footprint, 0.0, 0.0, 0.0)]),
        footprint_names=np.asarray([footprint_name]),
        trajectory_footprint_indices=np.zeros(len(trajectories), dtype=int),
    )


def plot_field_rollouts(
    robot_revision,
    field,
    generator_params,
    boundary_velocities,
    velocity_ranges,
    dt,
    max_time,
    output_path,
    data_output_path=None,
):
    """Render fixed-axis boundary rollouts for one configured field."""
    params = MecanumPhysicsParams()
    delay = response_time(robot_revision, generator_params)
    body_x_braking = abs(float(robot_revision["brake_deceleration"]["x"]))
    wheel_braking = individual_wheel_braking_deceleration(body_x_braking, params=params)
    results = [
        fixed_axis_braking_rollout(
            velocity,
            wheel_braking,
            delay,
            params=params,
            dt=dt,
            max_time=max_time,
        )
        for velocity in boundary_velocities
    ]

    footprint = footprint_for_field(robot_revision, field)
    if data_output_path is not None:
        save_rollout_data(
            data_output_path,
            boundary_velocities,
            results,
            dt,
            delay,
            field["name"],
            wheel_braking,
            footprint,
            footprint_name_for_field(robot_revision, field),
        )

    figure, axis = plt.subplots(figsize=(10, 10))
    stopped_count = 0
    for trajectory, _, stopped, _ in results:
        stopped_count += int(stopped)
        color = "tab:red" if stopped else "tab:orange"
        axis.plot(trajectory[:, 0], trajectory[:, 1], color=color, linewidth=0.8, alpha=0.35)
        x, y, yaw = trajectory[-1]
        axis.add_patch(
            Polygon(
                footprint_corners(footprint, x, y, yaw),
                closed=True,
                fill=False,
                edgecolor="tab:blue",
                linewidth=0.6,
                alpha=0.35,
            )
        )

    axis.add_patch(
        Polygon(
            footprint_corners(footprint, 0.0, 0.0, 0.0),
            closed=True,
            facecolor="lightsteelblue",
            edgecolor="black",
            alpha=0.75,
        )
    )
    vx_range, vy_range, omega_range = velocity_ranges
    axis.set_title(
        f"{field['name']}: Sliding-Kinodynamic Fieldset Rollouts\n"
        f"vx [{vx_range[0]:g}, {vx_range[1]:g}] m/s, "
        f"vy [{vy_range[0]:g}, {vy_range[1]:g}] m/s, "
        f"yaw [{omega_range[0]:g}, {omega_range[1]:g}] rad/s\n"
        f"response delay {delay:.3f} s, stopped {stopped_count}/{len(results)} "
        f"within {max_time:g} s"
    )
    axis.set_xlabel("world x [m]")
    axis.set_ylabel("world y [m]")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return len(results), delay, wheel_braking, stopped_count


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Render fixed-axis fieldset rollouts from a JSON configuration."
    )
    parser.add_argument(
        "config",
        nargs="?",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Input fieldset JSON file.",
    )
    parser.add_argument(
        "--field",
        action="append",
        help="Field-config name to render; repeat to select several fields.",
    )
    parser.add_argument(
        "--max-wheel-velocity",
        type=float,
        default=None,
        help=(
            "Wheel-speed limit [rad/s]; defaults to robot_revision dynamic_limit "
            "velocity max x / wheel radius."
        ),
    )
    parser.add_argument(
        "--sampling-degree",
        type=int,
        default=3,
        help="Surface sampling degree; degree 0 samples only polytope vertices.",
    )
    parser.add_argument("--dt", type=float, default=0.005, help="Integrator step [s].")
    parser.add_argument(
        "--max-time",
        type=float,
        default=5.0,
        help="Maximum sliding-braking duration [s].",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).with_name("rollout_output"),
        help="Directory for generated PNG files.",
    )
    parser.add_argument(
        "--data-output-dir",
        type=Path,
        default=Path(__file__).with_name("rollout_data"),
        help="Directory for compressed rollout .npz archives.",
    )
    parser.add_argument(
        "--save-rollout-data",
        action="store_true",
        help="Save rollout pose histories as compressed .npz archives.",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.sampling_degree < 0:
        raise ValueError("sampling-degree must be non-negative")
    if args.dt <= 0.0:
        raise ValueError("dt must be positive")
    if args.max_time <= 0.0:
        raise ValueError("max-time must be positive")
    configured_model = config.get("generator_params", {}).get("rollout_strategy")
    if configured_model not in (None, MODEL_NAME):
        raise ValueError(
            f"This generator only supports rollout strategy {MODEL_NAME!r}"
        )

    params = MecanumPhysicsParams()
    max_wheel_velocity = args.max_wheel_velocity
    if max_wheel_velocity is None:
        max_wheel_velocity = max_wheel_velocity_from_config(
            config["robot_revision"], params
        )
    if max_wheel_velocity <= 0.0:
        raise ValueError("max-wheel-velocity must be positive")

    max_vx, max_vy, max_omega = compute_wheel_velocity_limits(
        params, max_wheel_velocity
    )
    print(
        f"Kinematic limits: vx +/-{max_vx:.4f} m/s, "
        f"vy +/-{max_vy:.4f} m/s, omega +/-{max_omega:.4f} rad/s"
    )

    fields = config["field_configs"]
    if args.field:
        selected_names = set(args.field)
        fields = [field for field in fields if field["name"] in selected_names]
        missing = selected_names - {field["name"] for field in fields}
        if missing:
            raise ValueError(f"Unknown field names: {', '.join(sorted(missing))}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.save_rollout_data:
        args.data_output_dir.mkdir(parents=True, exist_ok=True)
    for field in fields:
        velocity_ranges = velocity_ranges_from_field(field)
        vertices, faces = polytope_faces(
            params, max_wheel_velocity, *velocity_ranges
        )
        boundary_velocities = sample_boundary_velocities(
            vertices, faces, sampling_degree=args.sampling_degree
        )
        (vx_lo, vx_hi), (vy_lo, vy_hi), (omega_lo, omega_hi) = (
            compute_truncated_extents(vertices)
        )
        print(
            f"{field['name']} requested limits: vx {velocity_ranges[0]}, "
            f"vy {velocity_ranges[1]}, omega {velocity_ranges[2]}"
        )
        print(
            f"  truncated extents: vx [{vx_lo:.4f}, {vx_hi:.4f}], "
            f"vy [{vy_lo:.4f}, {vy_hi:.4f}], "
            f"omega [{omega_lo:.4f}, {omega_hi:.4f}]"
        )
        print(
            f"  sampled {len(boundary_velocities)} kinematically feasible "
            "boundary velocities"
        )

        output_path = (
            args.output_dir
            / f"{field['name']}_{FILENAME_LABEL}_rollouts.png"
        )
        data_output_path = (
            args.data_output_dir / f"{field['name']}_{FILENAME_LABEL}_rollouts.npz"
            if args.save_rollout_data
            else None
        )
        count, delay, wheel_braking, stopped_count = plot_field_rollouts(
            config["robot_revision"],
            field,
            config["generator_params"],
            boundary_velocities,
            velocity_ranges,
            args.dt,
            args.max_time,
            output_path,
            data_output_path,
        )
        print(
            f"{field['name']}: {count} rollouts, response delay {delay:.3f} s, "
            f"strategy {MODEL_NAME}, wheel braking {wheel_braking:.4f} m/s^2, "
            f"stopped {stopped_count}/{count} -> "
            f"{output_path}"
            f"{f', {data_output_path}' if data_output_path is not None else ''}"
        )


if __name__ == "__main__":
    main()
