# Plan: integrate fixed-axis braking into fieldset_generator

## Goal and scope

Add the redux2 fixed-axis Coulomb braking model to the production field
generator on the `devel-ros2` branch as an explicitly selected, initially
opt-in alternative. Preserve existing generation behavior for configurations
that do not opt in. This plan does not authorize deploying changed safety
fields: model validation and safety approval are required before production use.

The prototype is in [mecanum_fixed_axis.py](mecanum_fixed_axis.py),
[velocity_polytope.py](velocity_polytope.py), and
[generate_rollouts_2_1.py](generate_rollouts_2_1.py). The target package is
[`fieldset_generator`](../../../locus_dev/src/fieldset_generator/fieldset_generator),
with configuration types in
[`safety_configuration`](../../../locus_dev/src/fieldset_generator/safety_configuration).

Target baseline inspected: `fieldset_generator` commit `b2d7d8e` (`devel-ros2`).
Recheck the target before implementation if it changes again.

## Existing integration points

- [`Generator.get_path`](../../../locus_dev/src/fieldset_generator/fieldset_generator/src/fieldset_generator/generators.py)
  samples the velocity limits of `field.next_field` (or `field` if absent),
  returns final poses paired with initial velocity in `(yaw, y, x)` order, and
  uses independent `velocities_to_min` profiles for X, Y, and yaw. It separately
  handles superstructure motion. When `yaw_response` is false, yaw acceleration
  is set to zero.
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
  carries `integrator_dt`, sample counts, and response time; the inspected
  baseline has no `use_updated_xy_braking_model` selector or updated-XY
  braking branch. Production uses robot response time plus the slowest sensor
  response time; the prototype uses the same combination.
- `GeneratorParams` uses `ConfigDict(extra='ignore')`: an older parser can
  silently discard an unrecognized new selector. Ensure the proposed opt-in
  cannot be mistaken for effective activation when configurations move between
  generator versions.
- The ROS 2 branch has a
  [`COLCON_IGNORE`](../../../locus_dev/src/fieldset_generator/fieldset_generator/COLCON_IGNORE)
  marker in `fieldset_generator`, whose build files still use catkin. The
  `safety_configuration` package uses ament. A normal colcon build will not
  build or test the generator package; the intended generator execution and
  test environment for this branch must be established before implementation.
- Redux2 integrates coupled body-frame translation and yaw and reports whether
  it stopped. It assumes equal wheel loading, fixed roller directions, hard
  Coulomb switching, and default geometry, mass, and yaw inertia. Its response
  delay currently uses `int(duration // dt)` whole steps, discarding the
  remainder. Those are prototype assumptions, not established production
  safety guarantees.

## Implementation sequence

1. **Confirm applicability and inputs.** Use every v2, a1 and a2 robot
   revision present in the target, with the loads and field types already
   defined for those robots. Before implementation, inventory those
   configurations and obtain approved wheelbase, wheel radius, roller
   orientation, mass/inertia, wheel-speed limit and braking calibration.
   Define how appliance loading and the per-field X/Y/yaw limits map to this
   coupled model, particularly DTS, `yaw_response=False`, and fields whose
   acceleration is not friction braking. Do not silently use the prototype
   defaults for unsupported or uncalibrated configurations.
2. **Add opt-in selections.** Extend `GeneratorParams` and its configuration
   serialization/validation with an explicit braking-model selector and a
   separate kinematic-polytope sampler flag. Both features default off; when
   the braking selector is absent and the sampler flag is off or absent,
   preserve current generation behavior exactly. Define and validate supported
   combinations, and reject configurations that enable the sampler unless the
   Coulomb-sliding braking model is selected. Reject unsupported robot/model
   combinations and invalid or missing model inputs explicitly. Address older
   readers that ignore unknown selector fields: define compatibility/version
   checks or an operational gate that makes unsupported activation visible
   rather than silently reverting to legacy. Document both selectors,
   supported configurations, units, and assumptions in the target package.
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
   Keep the existing independent-axis branch unchanged when the new selector
   is off.
5. **Add the kinematic-polytope sampler alongside the braking model.** Port
   `velocity_polytope.py` behind its own feature flag, default off and separate
   from the braking-model selector. Permit it only when the Coulomb-sliding
   model is selected; reject an enabled sampler flag with any other model
   selection. When the flag is off or absent, retain production's Cartesian
   boundary sampling. Map wheel-speed and sample-density inputs, and handle
   degenerate/empty velocity ranges. Establish whether restricting samples to
   the kinematic polytope is justified for the actual robot; do not assume
   sampled boundary points bound every relevant interior trajectory.
6. **Establish the field envelope.** Compare current final-pose footprint
   construction against the full trajectories, including delay and curved
   paths. Determine whether intermediate footprints or a conservative swept
   envelope are required. If so, design that change separately with the safety
   owners and verify that boundary filtering, smoothing, muting, sensor FOV
   clipping, buffering, and polygon simplification cannot remove required
   coverage. Preserve field-library, stationary, superstructure and
   appliance-specific paths unless explicitly approved otherwise.
7. **Resolve build and release path.** For the target ROS 2 branch, determine
   the supported way to build, execute, and test the generator. Agree on any
   required catkin-to-ament migration and test registration before changing
   build files or the ignore marker. Follow the major-version policy documented
   beside `GENERATOR_VERSION` for a braking-model change. Record model choice,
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
  unchanged with both features at their defaults. Test each selector's
  serialization and invalid values, rejection of the sampler when Coulomb
  sliding is not selected, supported selector combinations, and compatibility
  with older readers that ignore unknown fields.
- Compare legacy and new model outputs for representative robot/fieldset
  configurations and measured braking runs, including combined translation and
  yaw. Report stopping time, distance, trajectory and polygon differences;
  investigate any region in which the new field is smaller.
- Test time-step and sampling convergence, fractional delays, asymmetric
  limits, zero-width axes, low speeds, and trajectories that fail to stop.
  Compare the final polygon against a suitably dense full-trajectory footprint
  reference; define quantitative coverage margins and tolerances with safety
  owners before accepting results. Sampling alone is not a proof of coverage.
- Run the target's focused tests in the agreed, supported environment. The
  generator's existing catkin/nosetest and lint definitions are in
  [CMakeLists.txt](../../../locus_dev/src/fieldset_generator/fieldset_generator/CMakeLists.txt),
  but they are not exercised by a normal colcon build while `COLCON_IGNORE`
  is present. Establish and run the applicable generator checks rather than
  assuming colcon covers them. Separately run affected `safety_configuration`
  ament tests, then generate representative complete safety configurations and
  verify lidar coverage and downstream artifacts. Record runtime and memory
  changes.
- Require documented model/calibration review, applicable safety validation
  and release approval before enabling the model for production robots.

## Decisions required before implementation

1. What are the authoritative model parameters and conservative calibration,
   including appliance overrides and any DTS-specific behavior?
2. What swept-footprint coverage method, numerical margins and measured-data
   acceptance criteria are required for safety approval?
3. How will the generator be built, executed, and tested on the ROS 2 branch,
   given it is ignored by colcon and still uses catkin build definitions?

## Decisions captured

- **Robot and field scope:** Include all v2, a1 and a2 revisions that exist in
  the target configuration. Keep each robot's currently defined loads and
  field types; this work does not add new ones.
- **Meaning of “braking modes”:** There are no named braking-model modes in the
  current production generator. It uses independent X, Y and yaw stopping
  profiles, with the applicable acceleration limits supplied by each field.
  Fieldset generation uses an appliance-specific brake deceleration when
  configured and otherwise the robot value; DTS can use its own field limits,
  while library fields use robot braking limits. `yaw_response=False` disables
  yaw acceleration; it is not a separate braking model. The redux2 fixed-axis
  Coulomb model would be a new, explicit opt-in model, not an existing
  production mode.
- **Sampling:** Introduce the kinematic-polytope sampler at the same time as
  the Coulomb braking model, behind its own feature flag, default off. With the
  flag off or absent, retain the existing Cartesian boundary sampler. Enabling
  the sampler requires selecting the Coulomb-sliding model; other combinations
  must be rejected.