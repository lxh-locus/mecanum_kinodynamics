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

The physics and sampling modules have been carried into the target package as
[`mecanum_sliding_model.py`](../../../locus_dev/src/fieldset_generator/fieldset_generator/src/fieldset_generator/mecanum_sliding_model.py)
and
[`sampling_kinematic_limits.py`](../../../locus_dev/src/fieldset_generator/fieldset_generator/src/fieldset_generator/sampling_kinematic_limits.py),
respectively. Selector configuration and a fail-closed generation guard are in
place; production rollout integration and model validation remain incomplete.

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
  carries `integrator_dt`, sample counts, response time, and the new opt-in
  selectors. Production uses robot response time plus the slowest sensor
  response time; the prototype uses the same combination. The sliding model
  is not yet integrated into production rollouts.
- `GeneratorParams` uses `ConfigDict(extra='ignore')`: an older parser can
  silently discard an unrecognized new selector. Schema version `1.4` remains
  compatible with older schema-1 readers, so the schema version does not guard
  against this. Establish an operational gate before enabling the model: verify
  the actual generator version and model selection, and ensure the new model
  was used rather than silently reverting to legacy.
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

1. [ ] **Confirm applicability and inputs.** Use every v2, a1 and a2 robot
   revision present in the target, with the loads and field types already
   defined for those robots. Before implementation, inventory those
   configurations and obtain approved wheelbase, wheel radius, roller
   orientation, mass/inertia, wheel-speed limit and braking calibration.
   Define how appliance loading and the per-field X/Y/yaw limits map to this
   coupled model, particularly DTS, `yaw_response=False`, and fields whose
   acceleration is not friction braking. Do not silently use the prototype
   defaults for unsupported or uncalibrated configurations. The explicit
   questions this step must answer are enumerated in
   [Step 1 questions: applicability and inputs](#step-1-questions-applicability-and-inputs).
2. [x] **Add opt-in selections.** Extend `GeneratorParams` and its configuration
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
3. [ ] **Integrate and validate the sliding physics independently of plotting.**
   - [x] Carry `mecanum_fixed_axis.py` into the target package as
     `mecanum_sliding_model.py`.
   - [ ] Review and adapt the module to target package conventions and
     production-approved parameters.
   - [ ] Preserve and test body-frame transport, wheel contact and yaw moments,
     stopping thresholds, calibration and sign-crossing behavior. Define the
     maximum braking duration; fail generation with actionable field and
     velocity context if a rollout does not stop, rather than producing a
     truncated safety field.
4. [ ] **Adapt production rollouts.** Add a gated `get_path` branch after the
   superstructure special case. Use the actual field's permitted acceleration
   and `next_field` velocity limits under the approved mapping. Reuse
   `integrator_dt` and response-time inputs; explicitly decide and test
   fractional-delay integration rather than silently shortening the delay.
   Preserve pose coordinate conventions and `(pose, (yaw, y, x))` metadata.
   Keep the existing independent-axis branch unchanged when the new selector
   is off.
5. [ ] **Integrate the kinematic-polytope sampler alongside the braking model.**
   - [x] Carry `velocity_polytope.py` into the target package as
     `sampling_kinematic_limits.py`.
   - [ ] Update and validate module references, then wire it behind its own
     feature flag, default off and separate from the braking-model selector.
     Permit it only when the Coulomb-sliding model is selected; reject an
     enabled sampler flag with any other model selection. When the flag is off
     or absent, retain production's Cartesian boundary sampling.
   - [ ] Map wheel-speed and sample-density inputs, handle degenerate/empty
     velocity ranges, and establish whether restricting samples to the
     kinematic polytope is justified for the actual robot. Do not assume
     sampled boundary points bound every relevant interior trajectory.
6. [ ] **Establish the field envelope.** Compare current final-pose footprint
   construction against the full trajectories, including delay and curved
   paths. Determine whether intermediate footprints or a conservative swept
   envelope are required. If so, design that change separately with the safety
   owners and verify that boundary filtering, smoothing, muting, sensor FOV
   clipping, buffering, and polygon simplification cannot remove required
   coverage. Preserve field-library, stationary, superstructure and
   appliance-specific paths unless explicitly approved otherwise.
7. [ ] **Resolve build and release path.** For the target ROS 2 branch, determine
   the supported way to build, execute, and test the generator. Agree on any
   required catkin-to-ament migration and test registration before changing
   build    files or the ignore marker. Record model choice, calibration and generator
   version in the generated configuration where supported; update target
   documentation and release notes. Establish and verify the operational gate
   against older generators ignoring opt-in settings. Generate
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

## Step 1 questions: applicability and inputs

Implementation step 1 is a data-gathering and mapping-decision step. It is
complete when every question below has a recorded answer. Questions A.1–A.4
are inventory work against the target configuration; B.5–C.9 require data
from the target configs and the safety/hardware owners; D.10–F.16 are design
decisions that gate implementation steps 3–5.

### A. Configuration inventory — what must the model cover?

1. Which exact robot revisions exist under v2, a1, and a2? **Answer:**
   v2p0, v2p2, v2p3, v2p4, a1p1, a1p2, a1p3, and a2.
2. Which loads are defined for each revision? **Answer:** All loads.
3. Which field types are defined, and which use robot braking deceleration?
   **Answer:** Field types are normal operation, DTS, DTZ, protection,
   proximity, and superstructure. Stationary is a fieldset category; field
   libraries and buffering are generation mechanisms.

   | Field/path | Current `get_path()` behavior and deceleration source |
   |---|---|
   | Normal operation | Dynamic limits; `yaw_response=False`; excluded from Coulomb. |
   | DTS | Uses `get_path()` and DTS-specific limits, but does not use brakes; Coulomb model is inapplicable. |
   | DTZ | Appliance override, else robot brake deceleration, when DTS is absent; dynamic limits and excluded from Coulomb when DTS is present. |
   | Protection, proximity | Appliance brake override, else robot brake deceleration. |
   | Superstructure | Separate fixed elevator-response integration; non-`free_motion` library entries use special geometry. |
   | Non-superstructure library entries | `FieldGenerator` uses robot brake deceleration. |

   Dynamic limits and `brake_deceleration` are separate config values, though
   dynamic limits can govern deceleration. Dynamic-limit fields are excluded
   from Coulomb when their limits are not physical braking deceleration.
4. Which revision × load × field-type combinations need the new model or are
   excluded? **Answer:** No revisions or loads are excluded. Candidate paths
   are protection, proximity, DTZ without DTS, and non-superstructure library
   entries. Exclude DTS (including generated DTS stationary fields),
   superstructure, suppressed stationary-category fields, and contract
   manufacturer test geometry. Include buffered geometry only when derived
   from an in-scope field. Normal-operation and DTZ-with-DTS fields are
   excluded because their dynamic limits are not physical braking deceleration.

### B. Physical parameters — what are the approved values per revision?

The prototype has placeholder defaults in `MecanumPhysicsParams`
([mecanum_fixed_axis.py](mecanum_fixed_axis.py)); they are not approved
production values and must not be used as fallbacks.

5. For each robot revision, what are the approved half-wheelbase width and
   length, drive-wheel radius, and maximum wheel speed, and what is the
   authoritative source for each value?
6. For each revision and load, what body mass and yaw inertia should the model
   use, and what is the authoritative source for those load-dependent values?

**Answer / implementation:** Add the lightweight
`mecanum_parameters` module at
`src/fieldset_generator/safety_configuration/src/mecanum_parameters/mecanum_parameters.py`.
It will provide explicit robot geometry and wheel-speed parameters keyed by
robot revision (`type`, `subtype`), with no fallback to prototype defaults.
Keep body mass and yaw inertia in separate load-aware parameters rather than
revision-only entries. Assume equal wheel loading (¼ of the weight per wheel).

The generated templates and `laser_profiles` configurations record the
robot's overall footprint, limits, and sensor poses; appliance records include
cart `wheel_size`. These do not establish wheel-center spacing or the robot's
drive-wheel radius. The approved values and their authoritative source still
need to be identified and recorded before implementation.

### C. Braking calibration — what anchors the Coulomb model?

7. What is the authoritative source of braking deceleration per
    robot/appliance — the existing `brake_deceleration` configuration values,
    or measured braking runs? **Answer:** The existing `brake_deceleration` config values. (Measured runs are used to determine those values.)
8. Is the prototype's calibration convention
    (`individual_wheel_braking_deceleration`, which anchors the per-wheel
    deceleration to the body-x limit) the approved convention, or should
    calibration anchor to Y or the worst axis? **Answer:** Keep body-X as the
    anchor for now, but use the mass/inertia-aware calibration described in
    C.9 rather than assuming the prototype helper is sufficient.
9. When an appliance-specific brake deceleration override is configured,
    does it recalibrate the wheel-level parameter, and with which
    mass/inertia? **Answer:** Recalibrate for the appliance-specific override
    with a new calibration that accounts for mass and yaw inertia; the
    prototype helper alone does not. Use one conservative mass/inertia
    envelope per robot revision across all loads for calibration. Keep the
    underlying load-specific values separate as noted in B.6. The parameters
    and calibration values may temporarily live in the
    `mecanum_parameters` module specified in B. Add a TODO to add explicit
    per-wheel braking deceleration values to the imported robot config files.

### D. Limit mapping — how do independent X/Y/yaw limits feed a coupled model?

The production generator consumes independent per-field X, Y, and yaw
acceleration limits; the coupled model has essentially one friction parameter
plus geometry.

10. Given a field's separate X/Y/yaw limits, which drive the model?
    **Answer:** Calibrate on X only; accept Y/yaw differences. Reject
    generation only for invalid X calibration or missing/invalid inputs. **Answer** For the time being, we'll stick with the model's single friction parameter and ignore the others when the slidind coulomb model is in use. Note, there may be a difference between robot deceleration (active motor control) and braking deceleration (sliding).
11. Should coupled rollouts sample the same axis-aligned boundary of
    `next_field` velocity limits as current `get_path()`, or only the portion
    inside the mecanum kinematic polytope, preserving asymmetric positive and
    negative bounds? **Answer:** That will depend if the kinematic polytope sampling option is enabled. If enabled, yes, if not, use the current method.

### E. Special cases — which field behaviors are supported at all?

12. **DTS:** DTS fields use their own acceleration limits that are not
    friction braking. Is the Coulomb model applicable there, or must DTS
    fields reject/bypass the new model? **Answer:** The Coulomb model is not applicable here since DTS does not use brakes.
13. **`yaw_response=False`:** production zeroes yaw acceleration, but the
    coupled model inherently generates yaw moments. Is this combination
    supported, mapped somehow (e.g., force yaw rate to 0 in sampling), or
    rejected? **Answer:** Reject Coulomb generation with a clear error when
    `yaw_response=False`; do not generate the field.
14. **Non-friction acceleration fields** generally (anything whose limit is
    not physical braking): supported, mapped, or rejected? **Answer:** Exclude
    them from Coulomb generation. This includes normal-operation and
    DTZ-with-DTS fields, which use dynamic limits rather than physical
    braking deceleration.
15. **Superstructure / stationary / library fields:** confirmed out of scope
    (legacy path), or in scope? **Answer:** Non-superstructure library entries
    are in scope. Superstructure, suppressed stationary-category fields, and
    contract-manufacturer test geometry remain excluded.

### F. Rejection policy — what happens outside the supported set?

16. For each unsupported or uncalibrated (revision × load × field type)
    combination: should generation fail loudly, or fall back to the legacy
    model with the new selector effectively ignored? (The plan forbids
    silently using prototype defaults — so what is the explicit, visible
    behavior?) **Answer:** Fail the affected field with a clear error for
    unsupported fields and for in-scope combinations with missing or invalid
    calibration. Do not fall back to the legacy model; other fields may
    continue generating.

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
- **Versioning:** Schema version tracks configuration compatibility, not
  field geometry. The new optional configuration fields are a non-breaking
  change, so `SCHEMA_VERSION` is `1.4` (from `1.3`); readers check major
  versions and should continue to load schema-1 configurations in both
  directions. Keep Python dataclasses and any corresponding C++ struct fields
  consistent in required/optional status, and validate both loaders.
  Generator version tracks field-geometry changes independently of schema
  compatibility. The braking-model change warrants a major increment, so
  `GENERATOR_VERSION` is `3.0` (from `2.0`) and is recorded in
  `GeneratorParams.generator_version`. Neither version proves that an older
  generator honored an opt-in selector; that requires the operational gate
  described above.