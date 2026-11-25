import numpy as np

from generate_rollouts_2_1 import MODEL_NAME, save_rollout_data


def test_save_rollout_data_preserves_version_3_archive_schema(monkeypatch):
    captured = {}

    def capture_archive(path, **arrays):
        captured.update(arrays)

    monkeypatch.setattr(np, "savez_compressed", capture_archive)
    first_trajectory = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    second_trajectory = np.array([[0.0, 0.0, 0.0]])
    footprint = {
        "length": 2.0,
        "width": 1.0,
        "padding": 0.1,
        "x_offset": 0.2,
    }

    save_rollout_data(
        "unused.npz",
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [
            (first_trajectory, 0.25, True, 0.5),
            (second_trajectory, 0.5, False, 0.5),
        ],
        dt=0.005,
        delay=0.2,
        field_name="stationary",
        wheel_braking=0.5,
        footprint=footprint,
        footprint_name="robot:p3",
    )

    assert set(captured) == {
        "format_version",
        "model",
        "field_name",
        "initial_velocities",
        "poses",
        "lengths",
        "stop_times",
        "stopped",
        "dt",
        "response_time",
        "wheel_braking_deceleration",
        "footprint_vertices",
        "footprint_names",
        "trajectory_footprint_indices",
    }
    assert captured["format_version"] == 3
    assert captured["model"] == MODEL_NAME == "sliding-coulomb-fixed-axis"
    np.testing.assert_array_equal(captured["lengths"], [2, 1])
    np.testing.assert_array_equal(captured["poses"][0], first_trajectory)
    np.testing.assert_array_equal(captured["poses"][1, 0], second_trajectory[0])
    assert np.isnan(captured["poses"][1, 1]).all()
    np.testing.assert_array_equal(captured["stop_times"], [0.25, 0.5])
    np.testing.assert_array_equal(captured["stopped"], [True, False])
    np.testing.assert_array_equal(captured["footprint_names"], ["robot:p3"])
