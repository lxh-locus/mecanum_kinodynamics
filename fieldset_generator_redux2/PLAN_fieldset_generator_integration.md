# Plan: integrate fixed-axis braking into fieldset_generator

## Goal and scope

Add the redux2 fixed-axis Coulomb braking model to the production field
generator as an explicitly selected, initially opt-in alternative. Preserve
existing generation behavior for configurations that do not opt in. This plan
does not authorize deploying changed safety fields: model validation and safety
approval are required before production use.

The prototype is in [mecanum_fixed_axis.py](mecanum_fixed_axis.py),
[velocity_polytope.py](velocity_polytope.py), and
[generate_rollouts_2_1.py](generate_rollouts_2_1.py). The target package is
[`fieldset_generator`](../../../locus_dev/src/fieldset_generator/fieldset_generator),
with configuration types in
[`safety_configuration`](../../../locus_dev/src/fieldset_generator/safety_configuration).

## Existing integration points

- [`Generator.get_path`](../../../locus_dev/src/fieldset_generator/fieldset_generator/src/fieldset_generator/generators.py)
  samples the velocity limits of `field.next_field` (or `field` if absent),
  returns final poses paired with initial velocity in `(yaw, y, x)` order, and
  has independent-axis and updated XY braking branches. It separately handles
  superstructure motion.
- `make_base_field` transforms the existing sampled, padded footprint edges at
  **final poses only**, then filters, smooths, flattens, and possibly mutes the
  resulting boundary. `calculate_points` also has buffered, stationary,
  field-library and sensor-specific paths; these must not be bypassed.
- `FieldsetGenerator` selects appliance-specific brake deceleration when
  provided. Field types can instead use other acceleration limits, including
  DTS-related limits. `FieldGenerator` builds library fields using robot
  braking limits. The selected `OperationMode` and its `next_field` therefore
  matter; the prototype's unconditional robot `brake_deceleration.x` lookup is
  not a drop-in replacement.
- [`GeneratorParams`](../../../locus_dev/src/fieldset_generator/safety_configuration/src/safety_configuration/config.py)
  already carries `integrator_dt`, sample counts, response time, and
  `use_updated_xy_braking_model`. Production uses robot response time plus the
  slowest sensor response time; the prototype uses the same combination.
- Redux2 integrates coupled body-frame translation and yaw and reports whether
  it stopped. It assumes equal wheel loading, fixed roller directions, hard
  Coulomb switching, and default geometry, mass, and yaw inertia. Its response
  delay currently uses `int(duration // dt)` whole steps, discarding the
  remainder. Those are prototype assumptions, not established production
  safety guarantees.

## Implementation sequence

1. **Agree on applicability and inputs.** Identify the supported robot types,
   revisions, loads and braking modes; obtain approved wheelbase, wheel radius,
   roller orientation, mass/inertia, wheel-speed limit and braking calibration.
   Define how appliance loading and the per-field X/Y/yaw limits map to this
   coupled model, particularly DTS, `yaw_response=False`, and fields whose
   acceleration is not friction braking. Do not silently use the prototype
   defaults for unsupported or uncalibrated configurations.
2. **Add an opt-in selection.** Extend `GeneratorParams` and its configuration
   serialization/validation with an explicit braking-model selector. Define
   precedence and reject conflicts with `use_updated_xy_braking_model`; when
   absent, preserve both existing boolean-selected branches exactly. Reject
   unsupported robot/model combinations and invalid or missing model inputs
   explicitly. Document the selector, supported configurations, units, and
   assumptions in the target package.
3. **Port the physics independently of plotting.** Place the necessary code
   from `mecanum_fixed_axis.py` in the target Python package, using existing
   NumPy dependency and target conventions. Preserve and test body-frame
   transport, wheel contact and yaw moments, stopping thresholds, calibration
   and sign-crossing behavior. Define the maximum braking duration; fail
   generation with actionable field and velocity context if a rollout does not
   stop, rather than producing a truncated safety field.
4. **Adapt production rollouts.** Add a gated `get_path` branch after the
   superstructure special case. Use the actual field's permitted acceleration
   and `next_field` velocity limits under the approved mapping. Reuse
   `integrator_dt` and response-time inputs; explicitly decide and test
   fractional-delay integration rather than silently shortening the delay.
   Preserve pose coordinate conventions and `(pose, (yaw, y, x))` metadata.
   Keep both existing branches unchanged when the new selector is off.
5. **Decide sampling separately.** Redux2's truncated wheel-speed polytope and
   shrunk-contour sampler are not equivalent to production's Cartesian
   boundary sampling. First compare the model at identical initial velocities.
   If polytope sampling is approved, port `velocity_polytope.py` behind a
   separately explicit selection, map wheel-speed and sample-density inputs,
   and handle degenerate/empty velocity ranges. Establish whether restricting
   samples to the kinematic polytope is justified for the actual robot; do not
   assume sampled boundary points bound every relevant interior trajectory.
6. **Establish the field envelope.** Compare current final-pose footprint
   construction against the full trajectories, including delay and curved
   paths. Determine whether intermediate footprints or a conservative swept
   envelope are required. If so, design that change separately with the safety
   owners and verify that boundary filtering, smoothing, muting, sensor FOV
   clipping, buffering, and polygon simplification cannot remove required
   coverage. Preserve field-library, stationary, superstructure and
   appliance-specific paths unless explicitly approved otherwise.
7. **Version and release.** Follow the major-version policy documented beside
   `GENERATOR_VERSION` for a braking-model change. Record model choice,
   calibration and generator version in the generated configuration where
   supported; update target documentation and release notes. Generate
   comparison artifacts without overwriting existing approved configurations;
   retain rollback to the legacy model until reviewed and approved.

## Validation and acceptance

- Port focused redux2 unit tests for calibration, zero/cardinal/diagonal/yaw
  motion, sign changes, stop detection, delay rotation, invalid inputs and
  `max_time` exhaustion. Compare the port with redux2 for identical parameters,
  initial velocities and time steps, using stated numerical tolerances.
- Test both `FieldsetGenerator` and `FieldGenerator`, including appliance
  deceleration overrides, next-field bounds, DTS, stationary, superstructure,
  buffering, library fields, and sensor processing. Verify legacy outputs are
  unchanged with the selector absent and for both values of the existing flag.
- Compare legacy and new model outputs for representative robot/fieldset
  configurations and measured braking runs, including combined translation and
  yaw. Report stopping time, distance, trajectory and polygon differences;
  investigate any region in which the new field is smaller.
- Test time-step and sampling convergence, fractional delays, asymmetric
  limits, zero-width axes, low speeds, and trajectories that fail to stop.
  Compare the final polygon against a suitably dense full-trajectory footprint
  reference; define quantitative coverage margins and tolerances with safety
  owners before accepting results. Sampling alone is not a proof of coverage.
- Run the target's focused tests and its catkin/nosetest and lint checks
  described in
  [CMakeLists.txt](../../../locus_dev/src/fieldset_generator/fieldset_generator/CMakeLists.txt),
  then generate representative complete safety configurations and verify lidar
  coverage and downstream artifacts. Record runtime and memory changes.
- Require documented model/calibration review, applicable safety validation
  and release approval before enabling the model for production robots.

## Decisions required before implementation

1. Which robot revisions, loads, field types and braking modes are in scope?
2. What are the authoritative model parameters and conservative calibration,
   including appliance overrides and any DTS-specific behavior?
3. Should rollout sampling remain unchanged initially, or should the
   kinematic-polytope sampler be introduced separately?
4. What swept-footprint coverage method, numerical margins and measured-data
   acceptance criteria are required for safety approval?
