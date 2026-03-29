# Turntable CAD Scanner Design

## Goal

Build a non-commercial research pipeline that captures a single machined part with a fixed webcam and a continuously rotating USB turntable, reconstructs object geometry from the resulting video, and attempts fully automatic parametric CAD reconstruction. The primary editable output is CadQuery source with STEP and STL exports. The system must prefer a trustworthy mesh-only fallback over hallucinated CAD when confidence is low.

## Scope

### In Scope

- Single machined CAD-like part per scan
- Fixed webcam, fixed lighting, continuously rotating turntable
- Loose user setup with no required fiducials during capture
- Automatic frame selection from video
- Automatic foreground segmentation and turntable suppression
- Depth and pose estimation from selected views
- Fused point cloud and mesh reconstruction
- Automatic CAD generation with multiple research backends
- Candidate validation, ranking, and export
- Preservation of intermediate artifacts for debugging

### Out of Scope for V1

- Assemblies, touching parts, or multi-object scenes
- Transparent, highly reflective, or very dark glossy materials
- Guaranteed metrology-grade tolerances
- Interactive CAD editing
- Commercial deployment constraints
- Training new reconstruction or CAD models from scratch

## User Experience

1. The user places one machined part on the rotating turntable in front of the webcam.
2. The system records a short video covering at least one full revolution.
3. The pipeline selects high-quality frames, isolates the object, and reconstructs object-centric geometry.
4. The system runs multiple CAD backends on the normalized geometry.
5. The system validates each generated CAD program against the reconstructed geometry.
6. The system returns either:
   - a high-confidence CadQuery result plus STEP and STL exports, or
   - a mesh/point-cloud result with a low-confidence CAD status.

## Architecture

The system is organized as six stages with explicit handoff artifacts:

1. `capture`
   - Input: webcam stream
   - Output: raw video and capture metadata
2. `view_selection`
   - Input: raw video
   - Output: selected RGB frames with quality scores
3. `segmentation`
   - Input: selected RGB frames
   - Output: masked RGB frames, object masks, crop metadata
4. `reconstruction`
   - Input: masked frames
   - Output: per-view depth, confidence, intrinsics, extrinsics, fused point cloud, fused mesh
5. `cad_generation`
   - Input: normalized point cloud or mesh-derived point cloud
   - Output: generated CadQuery programs and execution logs
6. `validation`
   - Input: generated CAD candidates and fused reference geometry
   - Output: ranked candidates, fit metrics, exports, final status

Each stage writes artifacts to disk so failures are inspectable without rerunning the full stack.

## Capture Design

### Physical Assumptions

- The webcam remains fixed throughout capture.
- The turntable rotates at a constant unknown speed and cannot be started or stopped programmatically.
- The object rotates approximately around a stable vertical axis.
- Lighting should be stable, but v1 does not require a dedicated enclosure.

### Capture Strategy

- Record video bursts instead of still images.
- Capture at a moderate frame rate sufficient to oversample the rotation.
- Do not attempt motor synchronization in v1.
- Treat the setup as an object-centric equivalent of a moving camera around a static object.

### Frame Selection

The selector scores every frame on:

- blur or sharpness
- brightness and exposure sanity
- foreground coverage
- angular novelty relative to previously retained frames

The selector keeps a sparse set of sharp, distinct views distributed across one revolution. If the selected set does not cover enough unique viewpoints, the scan is rejected early.

## Segmentation Design

Foreground isolation is mandatory because both the depth model and the CAD backends are vulnerable to background leakage.

### Requirements

- Remove desk background and suppress the turntable surface as much as possible.
- Produce an object mask for every retained frame.
- Crop tightly around the object while preserving enough context for pose estimation.

### Failure Handling

- Reject frames whose masks are too small, too fragmented, or touch crop boundaries aggressively.
- Abort the scan when the object cannot be isolated consistently across the retained view set.

## Reconstruction Design

### Primary Reconstruction Path

Use Depth Anything 3 multi-view inference as the primary front end because it can output:

- depth maps
- confidence maps
- intrinsics
- extrinsics

The selected masked frames are passed to the DA3 multi-view pipeline. The returned depth and pose data are fused into a dense point cloud and mesh.

### Fallback Reconstruction Path

If the DA3 pose or depth quality is inconsistent, run a classical refinement path:

- use feature-based pose recovery or refinement on the selected frames
- optionally recover object-centric poses by transforming the rotating-object sequence into a virtual camera trajectory
- re-fuse the geometry after pose correction

This fallback exists to stabilize scans where the learned front end is close but not reliable enough for CAD inference.

### Fusion and Cleanup

After depth fusion:

- remove isolated outliers
- trim residual turntable geometry
- estimate normals for downstream mesh cleanup
- build a watertight or near-watertight mesh when possible
- normalize the object into a consistent centered coordinate frame

The normalized fused mesh is the canonical geometry artifact for downstream processing. The CAD backends receive a sampled point cloud derived from this normalized geometry.

## CAD Generation Design

### Primary Backend: `cadrille`

Use `cadrille` as the first-choice CAD generator because it is the strongest current open candidate for reverse engineering from point clouds and related modalities. It outputs CadQuery code directly and reports state-of-the-art results on DeepCAD, Fusion360, and CC3D.

### Secondary Backend: `CAD-Recode v1.5`

Use `CAD-Recode v1.5` as a simpler baseline and fallback. It also outputs CadQuery code and has better tolerance to noisy point clouds than earlier variants.

### Candidate Strategy

For each normalized scan:

- sample the fused geometry into the point-cloud format expected by the backend
- run `cadrille`
- run `CAD-Recode v1.5`
- allow multiple stochastic samples per backend when inference supports it

The system never trusts a single generated program blindly.

## Validation and Ranking

Generated CAD must be validated before it is surfaced to the user.

### Validation Steps

1. Execute CadQuery code in an isolated worker.
2. Reject code that fails to execute or does not produce a solid.
3. Export the produced geometry to mesh form.
4. Sample points from the generated CAD geometry.
5. Compare generated geometry against the fused reference geometry.
6. Rank candidates by fit and structural sanity.

### Ranking Signals

- Chamfer-style distance to the fused point cloud
- surface coverage and missing-region penalty
- invalidity flags from CadQuery execution
- heuristic penalties for obviously degenerate programs
- preference for simpler valid programs when geometric fit is comparable

### Final Output Policy

- If at least one candidate clears the validation threshold, return the best candidate as CadQuery, STEP, and STL.
- If all candidates fail or fit poorly, return the fused mesh and point cloud with an explicit low-confidence CAD status.

## Scale Handling

Editable CAD is much more useful when the scan scale is consistent.

V1 supports two scale modes:

- `calibrated`: one-time camera calibration and known scene geometry establish metric scale
- `assisted`: the user supplies one reference dimension after capture when metric scale is unstable

The system should preserve an unscaled normalized version for CAD inference and a metric version for exports and measurements.

## Data Model

The pipeline should persist the following artifacts per scan:

- raw capture video
- selected frames
- frame quality scores
- masks and crop metadata
- per-view depth maps
- per-view confidence maps
- intrinsics and extrinsics
- fused point cloud
- fused mesh
- normalized point cloud used for CAD inference
- generated CadQuery programs
- execution logs
- validation metrics
- final exports and status summary

These artifacts enable debugging and later benchmarking between backends.

## Failure Modes

### Expected Failure Cases

- reflective or transparent surfaces break segmentation or depth
- strong motion blur reduces useful view count
- severe self-occlusion yields incomplete geometry
- thin features disappear during fusion
- CAD generators output syntactically valid but geometrically wrong programs

### System Response

- fail early on bad capture quality
- expose the exact failing stage in the scan summary
- keep intermediate artifacts for inspection
- prefer mesh-only output to fabricated CAD success

## Testing Strategy

V1 validation should cover the pipeline at four levels.

### Stage Tests

- frame scoring on curated blur and lighting examples
- segmentation consistency on representative captures
- geometry fusion sanity on known test videos
- CAD execution and export validation on known-good sample programs

### Integration Tests

- end-to-end scan replay from recorded videos of simple machined parts
- comparison of `cadrille` and `CAD-Recode` outputs on the same reconstructed geometry
- regression checks on final fit metrics for benchmark scans

### Acceptance Dataset

Create a small internal scan set with parts such as:

- simple bracket
- stepped cylinder
- block with through-hole
- prismatic part with chamfer or fillet

This dataset should be captured with the actual webcam and turntable hardware rather than synthetic renders alone.

### Success Criteria

For a supported part, the system is successful when it returns either:

- a valid CadQuery program whose generated geometry matches the reconstructed scan closely enough to be useful, or
- a clear mesh-only fallback with an honest low-confidence CAD status

## Dependency Decisions

### Chosen Research Components

- `Depth Anything 3` for primary multi-view depth and pose inference
- `cadrille` for primary CAD generation
- `CAD-Recode v1.5` for baseline and fallback

### Rejected as Primary Backbone

- `Point2CAD`: requires precomputed surface-cluster labels and is too narrow for our front end
- `ComplexGen`: heavier operational burden and awkward platform constraints for v1
- `Point2Cyl`: interesting auxiliary direction, but narrower than the selected backends

## Implementation Boundaries

The first implementation cycle should focus on one working vertical slice:

- record one scan
- select views
- reconstruct one fused mesh and point cloud
- run both CAD backends on the normalized geometry
- validate outputs
- export the best result or a mesh-only fallback

The implementation should defer training custom models, UI polish, and advanced capture automation until this vertical slice is working reliably.
