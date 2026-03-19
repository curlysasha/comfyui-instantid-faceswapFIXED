# InstantID Workflow Guide

This guide explains what each custom node does, how the nodes fit together, and which example workflow to start from.

This extension works only with SDXL checkpoints.

## How InstantID works in this repo

This repo combines two kinds of conditioning:

- Identity conditioning: built from a reference face with `FaceEmbed` -> `FaceEmbedCombine`, then optionally applied to the model with `InstantIdAdapterApply`
- Structure conditioning: built from a face control image and applied with `ControlNetInstantIdApply`

In practice, the best workflows usually use both:

- `InstantIdAdapterApply` for stronger identity transfer
- `ControlNetInstantIdApply` for pose and facial layout control

You can still get usable results with ControlNet alone, and some example workflows do that on purpose.

## Node reference

### Model loading

#### `LoadInsightface`

Loads the InsightFace detector/embedding model.

Use it when:

- you need to extract face embeddings from a reference image
- you want `PreprocessImage` to auto-generate a control image
- you want `AngleFromFace` to estimate rotation

Outputs:

- `INSIGHTFACE_APP`

#### `LoadInstantIdAdapter`

Loads the InstantID adapter weights and the resampler.

Use it when:

- you want to apply the InstantID adapter to the SDXL model
- you need the resampler for `FaceEmbedCombine`

Outputs:

- `INSTANTID_ADAPTER`
- `RESAMPLER`

### Identity building

#### `FaceEmbed`

Detects the largest face in a reference image and extracts a 512-dim face embedding.

Use it when:

- you have one or more identity reference images
- you want to chain multiple references together before combining them

Behavior notes:

- if no face is found, it returns an empty embedding instead of crashing
- if you pass an existing `FACE_EMBED`, the new embedding is appended to it

Outputs:

- `FACE_EMBED`

#### `FaceEmbedCombine`

Takes one or more `FACE_EMBED` tensors, averages them, and runs them through the resampler to create face conditioning.

Use it when:

- you are done collecting reference faces
- you need conditioning for either the adapter or ControlNet node

Behavior notes:

- if the input is empty, it outputs zero conditioning so workflows keep running

Outputs:

- `FACE_CONDITIONING`

### Core InstantID application

#### `InstantIdAdapterApply`

Patches the SDXL model with InstantID attention replacements.

Use it when:

- likeness is too weak with ControlNet alone
- you want stronger identity influence from the reference face

Skip it when:

- you want the simplest possible setup
- you are intentionally testing ControlNet-only behavior

Important:

- if `strength` is `0`, it returns the input model unchanged
- if no valid face conditioning exists, it skips itself

Outputs:

- patched `MODEL`

#### `ControlNetInstantIdApply`

Applies InstantID ControlNet conditioning to positive and negative prompt conditioning.

Use it when:

- you have a face control image and want pose/layout guidance
- you want the main InstantID conditioning path used by most workflows in this repo

Important:

- positive conditioning gets the real face conditioning
- negative conditioning gets zeroed face conditioning
- if no valid face conditioning exists, it returns the original conditioning unchanged

Outputs:

- `positive`
- `negative`

#### `InstantIdAndControlnetApply`

Convenience subgraph that wraps:

- `LoadInstantIdAdapter`
- `FaceEmbedCombine`
- `ControlNetLoader`
- `InstantIdAdapterApply`
- `ControlNetInstantIdApply`

Use it when:

- you want fewer nodes in a custom graph
- you already have raw face embeds and control image ready

### Preprocess and geometry

#### `PreprocessImage`

Crops the masked area, adds uniform padding, resizes it, and optionally generates a control image if InsightFace is connected.

This is the hub node for face-swap and masked refinement workflows.

Use it when:

- you want to cut out a masked region for inpaint/swap
- you need `x`, `y`, original size, and resized size for recompositing
- you want automatic control-image generation from detected landmarks

Outputs:

- `resized_image`
- `mask`
- `control_image`
- `x`, `y`
- `original_width`, `original_height`
- `new_width`, `new_height`

#### `PreprocessImageAdvanced`

Same job as `PreprocessImage`, but with per-side padding and explicit upscale method.

Use it when:

- the crop needs asymmetric padding
- the automatic crop feels too tight on one side
- you want more control over resize quality

#### `AngleFromFace`

Estimates the angle needed to align a face inside the masked region.

Use it when:

- the face is tilted or sideways
- you want to automate the rotation step used in advanced workflows

Best for:

- moderate rotations

Less reliable for:

- extreme profile or heavily distorted faces

#### `RotateImage`

Rotates an image and expands the canvas so nothing is clipped.

Use it when:

- aligning a tilted face before preprocessing
- rotating generated output back into the original orientation

#### `ComposeRotated`

Removes the extra padding introduced by rotation so the result matches the original frame size again.

Use it when:

- you rotated an image before processing and now need to merge it back cleanly

### Manual control

#### `KpsMaker`

Loads a saved keypoint-control image and optional mask produced by the UI tool.

Use it when:

- auto landmark detection fails
- you want to place a face from scratch in text-to-image workflows
- you need manual control over face position, tilt, and scale

This is the key node for prompt-only generation and difficult face poses.

## Common data flow

### Identity path

```text
LoadInsightface
  -> FaceEmbed (one or more times)
  -> FaceEmbedCombine
  -> FACE_CONDITIONING
```

### Full swap path

```text
Reference image -> FaceEmbed -> FaceEmbedCombine -----> InstantIdAdapterApply (optional) -> model
Target image + mask -> PreprocessImage -> control_image -> ControlNetInstantIdApply -> prompts
PreprocessImage -> resized_image/mask -> VAE encode -> KSampler -> VAE decode -> scale -> composite back
```

### Prompt-to-image path

```text
Reference image -> FaceEmbed -> FaceEmbedCombine
KpsMaker -> control_image
EmptyLatentImage -> KSampler
InstantIdAdapterApply + ControlNetInstantIdApply -> guided generation
```

## Workflow patterns

### 1. Minimal concept: `workflows/very_simple.json`

Start here if you want the smallest possible graph to understand the concept.

Best for:

- learning the data flow
- validating model files and dependencies

### 2. Basic masked face swap: `workflows/simple.json`

This is the baseline inpaint-style swap workflow.

Pattern:

- load reference face
- load target image and mask
- crop target face region with `PreprocessImage`
- build face conditioning
- apply InstantID ControlNet
- sample only inside the masked latent
- composite the result back into the original image

Best for:

- normal face swaps
- learning the standard recomposition pattern

Key detail:

- this workflow emphasizes the ControlNet path and uses the adapter load mostly to get the resampler

### 3. Basic swap with stronger identity: `workflows/simple_with_adapter.json`

Same overall structure as `simple.json`, but also patches the model with `InstantIdAdapterApply`.

Best for:

- stronger identity likeness
- cases where ControlNet-only output drifts too far from the reference face

Use this when:

- the face looks correct in pose but not enough like the reference

### 4. Multi-reference identity blend: `workflows/simple_two_embeds.json`

Chains two `FaceEmbed` nodes before `FaceEmbedCombine`.

Best for:

- blending two faces
- providing multiple photos of the same person
- stabilizing identity with varied references

Rule of thumb:

- use multiple refs when one photo has a difficult angle, poor lighting, or expression mismatch

### 5. Manual keypoints: `workflows/draw_kps.json`

Replaces automatically generated control image logic with manual landmark placement from `KpsMaker`.

Best for:

- `No face detected in pose image`
- extreme expressions or stylized inputs
- precise manual placement

Use this when auto control images are wrong or missing.

### 6. Rotation-aware manual workflow: `workflows/draw_kps_rotate.json`

Adds rotation before processing and then rotates the generated result back.

Best for:

- profile faces
- heavily tilted heads
- difficult crops where landmarks only make sense after alignment

Pattern:

- rotate target and/or control setup
- preprocess and generate in aligned space
- rotate result back
- remove padding with `ComposeRotated`

### 7. Auto-rotation workflow: `workflows/auto_rotate.json`

Uses `AngleFromFace` to estimate rotation from the masked face area instead of requiring manual angle entry.

Best for:

- moderate head tilt
- users who want alignment help without placing manual KPS for rotation

Fallback:

- if the detected angle is bad, switch to `draw_kps_rotate.json`

### 8. Prompt-only identity generation: `workflows/promp2image.json`

Builds an image from prompts plus a reference face, without starting from a source face region.

Pattern:

- build identity from reference face
- draw desired face placement with `KpsMaker`
- create latent with `EmptyLatentImage`
- apply adapter and ControlNet
- sample from scratch

Best for:

- character generation
- identity-preserving text-to-image
- placing a face in a new scene

### 9. Prompt-to-image detail pass: `workflows/promp2image_detail_pass.json`

Two-pass workflow:

- pass 1 generates the overall image and rough face placement
- pass 2 crops the face area, refines it, and composites the improved result back

Best for:

- small faces in the initial generation
- soft or distorted facial details
- preserving composition while improving the face region only

This is the best example to follow when the overall image is good but the face needs a cleanup pass.

### 10. Two-face generation and enhancement: `workflows/prompts2img_2faces_enhancement.json`

This is the most complex example in the repo.

Pattern:

- build two separate identities from two reference faces
- build two separate control-image regions
- apply InstantID conditioning separately for each face
- combine conditioning branches
- run later masked enhancement passes one face at a time

Best for:

- two-character scenes
- preserving different identities in one image
- advanced multi-pass pipelines

### 11. Generic masked inpaint helper: `workflows/inpaint.json`

This is not an InstantID workflow, but it demonstrates the reusable crop/inpaint/recompose pattern.

Best for:

- learning how `PreprocessImage` can be used outside face swap
- building your own non-InstantID masked workflows

## Which workflow should I start with?

Use this quick decision guide:

- I want a normal face swap: `workflows/simple.json`
- I want stronger identity: `workflows/simple_with_adapter.json`
- I want to use two references: `workflows/simple_two_embeds.json`
- Auto face detection fails: `workflows/draw_kps.json`
- The face is tilted or sideways: `workflows/auto_rotate.json` or `workflows/draw_kps_rotate.json`
- I want prompt-only generation: `workflows/promp2image.json`
- The generated face is too soft: `workflows/promp2image_detail_pass.json`
- I need two distinct faces in one image: `workflows/prompts2img_2faces_enhancement.json`

## Practical rules

- Mask the whole editable region, not just the nose or eyes. Include hair, hat, or face boundary if you expect those to change.
- If face detection fails, first try a larger mask or larger padding.
- If automatic landmarks look wrong, use `KpsMaker`.
- If the face is rotated heavily, align it first with `AngleFromFace` or manual rotation.
- If likeness is weak, add `InstantIdAdapterApply` or increase its strength slightly.
- If likeness is good but local detail is poor, add a second masked refinement pass.
- Keep generated crop sizes around SDXL-friendly values such as `1024x1024` when possible.

## Node choice cheat sheet

| If you need... | Use... |
|---|---|
| Load face detector / embedder | `LoadInsightface` |
| Load InstantID adapter + resampler | `LoadInstantIdAdapter` |
| Extract one face reference | `FaceEmbed` |
| Merge one or more references into conditioning | `FaceEmbedCombine` |
| Stronger identity influence on the model | `InstantIdAdapterApply` |
| Pose/layout control for face generation | `ControlNetInstantIdApply` |
| One-node convenience wrapper | `InstantIdAndControlnetApply` |
| Crop and resize masked region | `PreprocessImage` |
| Asymmetric padding / resize control | `PreprocessImageAdvanced` |
| Estimate alignment angle | `AngleFromFace` |
| Rotate image for aligned processing | `RotateImage` |
| Remove extra rotation padding | `ComposeRotated` |
| Manual landmark placement | `KpsMaker` |

## Troubleshooting

### No face detected in reference image

- Try a larger, clearer face image
- Use a different photo with a more frontal angle
- If you chain multiple refs, make sure at least one has a detectable face

### No face detected in pose image

- Enlarge the mask
- Increase padding in `PreprocessImage` or `PreprocessImageAdvanced`
- Use `KpsMaker` instead of auto-generated control image

### Face shape is correct but identity is weak

- switch from `simple.json` to `simple_with_adapter.json`
- increase adapter strength gradually
- use multiple reference images with `FaceEmbed`

### Identity is good but the face is blurry or deformed

- add a second detail pass
- follow `workflows/promp2image_detail_pass.json`
- refine only the face region instead of regenerating the whole image

### Sideways or tilted faces break the workflow

- use `AngleFromFace` for automatic rotation
- if that fails, use `draw_kps_rotate.json` and set the angle manually

### Output looks like a normal image with no face swap

This can happen when no valid face conditioning was produced. The nodes are designed to fail safely instead of crashing.

Check:

- whether `FaceEmbed` actually found a face
- whether `FaceEmbedCombine` got non-empty embeddings
- whether your ControlNet image is connected and sensible

## Suggested learning order

1. `workflows/simple.json`
2. `workflows/simple_with_adapter.json`
3. `workflows/simple_two_embeds.json`
4. `workflows/draw_kps.json`
5. `workflows/auto_rotate.json`
6. `workflows/promp2image.json`
7. `workflows/promp2image_detail_pass.json`
8. `workflows/prompts2img_2faces_enhancement.json`

## Final takeaway

If you remember only one thing, remember this pipeline:

```text
Reference face -> FaceEmbed -> FaceEmbedCombine
Target/control image -> PreprocessImage or KpsMaker
Optional stronger identity -> InstantIdAdapterApply
Main guidance -> ControlNetInstantIdApply
Masked sampling -> decode -> scale -> composite back
```

That pattern covers nearly every workflow in this repository.
