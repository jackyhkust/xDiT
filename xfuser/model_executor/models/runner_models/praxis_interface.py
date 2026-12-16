"""Typed (v2) interface of Praxis-1: the video rollout from one first frame.

Praxis-1 (Runway) is a video and action model of one robot arm with an exterior camera and
a wrist camera. This interface serves its video rollout, the autoregressive eval of
praxis-1-oss: from a first frame and a prompt, each call samples the next chunk of video,
conditioned on the model's own past frames. Chunk 0 has 21 frames and every later chunk 24,
at 15 fps, so 8 chunks are 189 frames (12.6 s). Chunk c samples its noise with the seed
``1000 * seed + c``. No action or proprio enters the video.

The first frame is a canvas of the checkpoint: the exterior and the wrist images side by
side, each at the tile size of the checkpoint (224 x 416 for the base checkpoint, so a
224 x 832 canvas).

A session streams the same rollout one chunk per step; a step can change the prompt from
its chunk on.
"""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from xfuser.interface.contract import ModelInterface, OutputSpec
from xfuser.interface.fields import ImageInput
from xfuser.interface.outputs import VideoOutput
from xfuser.interface.request import Request, seed_field

FPS = 15
FIRST_CHUNK_FRAMES = 21
CHUNK_FRAMES = 24


class PraxisOptions(BaseModel):
    """Deployment settings of Praxis-1."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    checkpoint: str = Field(
        "runwayml/praxis-1-base",
        description="Checkpoint directory or Hugging Face repo id. A base checkpoint (embodiment base) gets "
        "single-arm action heads in memory; the video does not read them.",
    )
    vae_weights: str = Field(
        "Wan-AI/Wan2.2-TI2V-5B",
        description="Wan2.2 VAE: a .pth file, a directory that holds Wan2.2_VAE.pth, or a Hugging Face repo id.",
    )
    text_encoder: str = Field("Qwen/Qwen3.5-2B", description="Qwen3.5-2B text encoder: a directory or a repo id.")
    tile_height: int = Field(224, gt=0, multiple_of=32, description="Camera tile height of a base checkpoint.")
    tile_width: int = Field(416, gt=0, multiple_of=32, description="Camera tile width of a base checkpoint.")
    antialias: bool = Field(True, description="Antialiased resize of the camera tiles of a base checkpoint.")
    attention_backend: Optional[Literal["triton", "flash", "cudnn"]] = Field(
        "triton",
        description="Attention backend of the encoder and decoder towers; None keeps the one of the checkpoint. "
        "flash and cudnn run on NVIDIA GPUs only.",
    )
    max_chunks: int = Field(
        4, ge=2, description="Chunks in the window of a call: the anchor and at most max_chunks - 1 past chunks."
    )
    repeatable: bool = Field(
        True,
        description="Bitwise repeatable chunks across runs: sets PRAXIS_ROCM_VAE_MIOPEN_FIND=0 and "
        "TRITON_CACHE_AUTOTUNING=1 where the environment does not set them. The first run writes the "
        "autotune choices to the Triton cache, and later runs read them. On MI355, a chunk takes about 11% longer.",
    )


class PraxisRollout(Request):
    """A whole rollout from a first frame, returned as one video."""

    first_frame: ImageInput = Field(
        description="First-frame canvas: the exterior and wrist images side by side at the tile size of the "
        "checkpoint (224 x 832 for the base checkpoint)."
    )
    prompt: str = Field(description="Task instruction, for example 'put the marker in the cup'.")
    negative_prompt: Optional[str] = Field(
        None, description="Text of the unguided pass. None uses the negative prompt of the praxis-1-oss eval."
    )
    chunks: int = Field(8, ge=1, description="Chunks to sample: 21 frames, then 24 frames per chunk.")
    seed: Optional[int] = seed_field()


class PraxisSession(Request):
    """Starts a rollout from a first frame; each step samples its next chunk."""

    first_frame: ImageInput = Field(
        description="First-frame canvas: the exterior and wrist images side by side at the tile size of the "
        "checkpoint (224 x 832 for the base checkpoint)."
    )
    prompt: str = Field(description="Task instruction, until a step changes it.")
    negative_prompt: Optional[str] = Field(
        None, description="Text of the unguided pass. None uses the negative prompt of the praxis-1-oss eval."
    )
    chunks: Optional[int] = Field(
        8,
        ge=1,
        description="Chunks of the session; the metadata of the last step has last true. None streams until "
        "the session closes.",
    )
    seed: Optional[int] = seed_field()


class PraxisStep(Request):
    """Samples the next chunk of the session."""

    prompt: Optional[str] = Field(None, description="New task instruction from this chunk on. None keeps the prompt.")


PRAXIS_INTERFACE = ModelInterface(
    summary="Robot video world model: from a first frame and a prompt, roll out the video chunk by chunk.",
    request_type=PraxisRollout,
    outputs=(
        OutputSpec(
            "video",
            VideoOutput,
            "Frames at 15 fps: the whole rollout for a request, the new frames of the chunk for a session step.",
        ),
    ),
    session_type=PraxisSession,
    step_type=PraxisStep,
)
